#!/usr/bin/env python
"""Build strict no-leakage live shadow v2 scenarios or emit a blocked manifest."""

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
    parser.add_argument("--per-type", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = rag_live_shadow_service.build_strict_scenarios(
        per_type=max(1, args.per_type),
        force=args.force,
    )
    print(json.dumps({
        "scenario_set_version": manifest.get("scenario_set_version"),
        "scenario_count": manifest.get("scenario_count"),
        "scenario_distribution": manifest.get("scenario_distribution"),
        "status": manifest.get("status"),
        "locked": manifest.get("locked"),
        "strict_no_leakage": manifest.get("strict_no_leakage"),
        "strict_overlap_count": (manifest.get("strict_leakage") or {}).get("strict_overlap_count"),
        "blocker": manifest.get("blocker"),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if manifest.get("status") == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
