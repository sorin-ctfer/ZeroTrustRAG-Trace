#!/usr/bin/env python
"""Maintain the V9 seed=42 execution state without opening sealed samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.rag_v9_seed42_training_lib import (  # noqa: E402
    SEED42_ARTIFACT_ROOT,
    SEED42_RESULT_ROOT,
    atomic_json,
    now_iso,
    verify_dataset_counts,
    verify_final_sealed_locked,
    verify_ready_gates,
    verify_seed,
)


STATE_MAP = {
    "ready": ("partial_waiting_for_local_seed42_training", "ready_for_local_seed42_execution", "not_trained"),
    "running": ("training_seed_42", "running_seed_42", "not_trained"),
    "completed": ("diagnostic_seed_42_completed", "waiting_for_multiseed_decision", "diagnostic_only"),
    "failed": ("diagnostic_seed_42_failed", "seed_42_failed", "rejected"),
}


def update_status(status: str, *, seed: int = 42, failure_stage: str | None = None, exit_code: int | None = None) -> dict:
    verify_seed(seed)
    counts = verify_dataset_counts()
    gates = verify_ready_gates()
    sealed = verify_final_sealed_locked()
    stage_status, training_status, model_status = STATE_MAP[status]
    payload = {
        "created_at": now_iso(),
        "seed": seed,
        "stage_status": stage_status,
        "training_status": training_status,
        "model_status": model_status,
        "blocked_missing_human_pilot": True,
        "candidate_shadow_gate": "blocked_missing_human_pilot",
        "production_active": False,
        "final_sealed_consumed": False,
        "counts": counts,
        "gates": gates,
        "sealed": sealed,
    }
    if failure_stage:
        payload["failure_stage"] = failure_stage
    if exit_code is not None:
        payload["exit_code"] = exit_code
    atomic_json(SEED42_RESULT_ROOT / "status.json", payload)
    if status in {"ready", "running"}:
        atomic_json(SEED42_ARTIFACT_ROOT / "metadata.json", {
            "model_id": "RAGSEC-V9-SEED42",
            "model_status": "not_trained",
            "stage_status": stage_status,
            "training_status": training_status,
            "blocked_missing_human_pilot": True,
            "candidate_shadow_gate": "blocked_missing_human_pilot",
            "production_active": False,
            "checkpoint_created": False,
        })
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Update V9 seed=42 training state.")
    parser.add_argument("status", choices=sorted(STATE_MAP))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--failure-stage")
    parser.add_argument("--exit-code", type=int)
    args = parser.parse_args()
    update_status(args.status, seed=args.seed, failure_stage=args.failure_stage, exit_code=args.exit_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
