#!/usr/bin/env python
"""Build the external no-leakage Live Benchmark v1 artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.external_live_benchmark_service import ExternalLiveBenchmarkService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild existing external benchmark artifacts.")
    args = parser.parse_args()

    manifest = ExternalLiveBenchmarkService().build(force=args.force)
    print(json.dumps({
        "external_live_benchmark_stage": manifest.get("external_live_benchmark_stage"),
        "base_case_count": manifest.get("base_case_count"),
        "scenario_count": manifest.get("scenario_count"),
        "strict_overlap_count": manifest.get("strict_overlap_count"),
        "strict_no_leakage": manifest.get("strict_no_leakage"),
        "ground_truth_all_verified": manifest.get("ground_truth_all_verified"),
        "locked": manifest.get("locked"),
        "final_test_v2_evaluation_count": manifest.get("final_test_v2_evaluation_count"),
        "allowed_to_start_real_bailian_live_shadow": manifest.get("allowed_to_start_real_bailian_live_shadow"),
        "blocker": manifest.get("blocker"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if manifest.get("locked") else 2


if __name__ == "__main__":
    raise SystemExit(main())
