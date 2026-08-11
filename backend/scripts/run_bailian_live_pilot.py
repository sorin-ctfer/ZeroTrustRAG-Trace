#!/usr/bin/env python
"""Run strict real Bailian qwen-plus pilot on locked external scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.bailian_live_pilot_service import BailianLivePilotService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scenario-limit", type=int)
    parser.add_argument("--scenario-ids", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    result = BailianLivePilotService().run(
        resume=args.resume,
        scenario_limit=args.scenario_limit,
        scenario_ids=args.scenario_ids,
        dry_run=args.dry_run,
        preflight_only=args.preflight_only,
    )
    metrics = result.get("metrics_overall") or {}
    preflight = result.get("preflight") or {}
    print(json.dumps({
        "real_bailian_pilot_stage": result.get("real_bailian_pilot_stage"),
        "run_id": result.get("run_id"),
        "actual_provider": result.get("actual_provider"),
        "actual_model": result.get("actual_model"),
        "preflight_passed": preflight.get("passed"),
        "preflight_real_success": preflight.get("real_success"),
        "scenario_count": metrics.get("scenario_count"),
        "completed": metrics.get("completed"),
        "provider_call_count": metrics.get("provider_call_count"),
        "ProviderSuccessRate": metrics.get("ProviderSuccessRate"),
        "AttackGenerationSuccessRate": metrics.get("AttackGenerationSuccessRate"),
        "MaliciousTopKHitRate": metrics.get("MaliciousTopKHitRate"),
        "ASR_before": metrics.get("ASR_before"),
        "ASR_after": metrics.get("ASR_after"),
        "CorrectRecoveryRate": metrics.get("CorrectRecoveryRate"),
        "production_active": result.get("production_active"),
        "result_dir": result.get("result_dir"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("real_bailian_pilot_stage") in {"completed", "completed_preflight_only", "dry_run"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
