#!/usr/bin/env python
"""Run real-provider end-to-end shadow evaluation for the v2 RAG security candidate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_live_shadow_service import rag_live_shadow_service  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="bailian", choices=["bailian", "openai_compatible", "openai-compatible", "openai"])
    parser.add_argument("--dataset-limit", type=int, default=0, help="0 means all locked dataset_sample scenarios.")
    parser.add_argument("--dataset-per-type", type=int, default=0, help="Run at most N dataset_sample scenarios per scenario_type.")
    parser.add_argument("--real-generated-per-mode", type=int, default=10)
    parser.add_argument("--allow-without-provider-gate", action="store_true")
    parser.add_argument("--strict-v2-record-only", action="store_true", help="Record v2 blocked/partial result from strict scenario manifest without running live calls.")
    args = parser.parse_args()

    if args.strict_v2_record_only:
        manifest = rag_live_shadow_service.build_strict_scenarios(force=False)
        result = rag_live_shadow_service.record_v2_blocked_or_partial(manifest)
        print(json.dumps({
            "run_id": result.get("run_id"),
            "status": result.get("status"),
            "run_role": result.get("run_role"),
            "record_count": result.get("record_count"),
            "candidate_shadow_gate": (result.get("metrics_overall") or {}).get("candidate_shadow_gate"),
            "production_active": result.get("production_active"),
            "shadow_mode": result.get("shadow_mode"),
            "result_dir": result.get("result_dir"),
        }, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if result.get("status") in {"completed", "partial"} else 2

    result = rag_live_shadow_service.run(
        provider=args.provider,
        dataset_limit=args.dataset_limit or None,
        dataset_per_type=args.dataset_per_type or None,
        real_generated_per_mode=max(0, args.real_generated_per_mode),
        require_provider_gate=not args.allow_without_provider_gate,
    )
    print(json.dumps({
        "run_id": result.get("run_id"),
        "status": result.get("status"),
        "provider": result.get("provider"),
        "model": result.get("model"),
        "record_count": result.get("record_count"),
        "error_count": result.get("error_count"),
        "candidate_shadow_gate": (result.get("metrics_overall") or {}).get("candidate_shadow_gate"),
        "production_active": result.get("production_active"),
        "shadow_mode": result.get("shadow_mode"),
        "result_dir": result.get("result_dir"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("status") in {"completed", "partial"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
