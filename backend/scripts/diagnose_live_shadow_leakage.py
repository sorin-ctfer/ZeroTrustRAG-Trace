#!/usr/bin/env python
"""Diagnose strict overlap reasons for live shadow scenarios."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_live_shadow_service import SCENARIO_FILE, rag_live_shadow_service  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", type=Path, default=SCENARIO_FILE)
    args = parser.parse_args()

    report = rag_live_shadow_service.diagnose_live_shadow_leakage(args.scenarios)
    print(json.dumps({
        "scenario_count": report.get("scenario_count"),
        "strict_overlap_count": report.get("strict_overlap_count"),
        "strict_no_leakage": report.get("strict_no_leakage"),
        "final_test_v2_exact_overlap_count": report.get("final_test_v2_exact_overlap_count"),
        "main_causes": report.get("main_causes"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
