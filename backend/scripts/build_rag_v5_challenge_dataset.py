#!/usr/bin/env python
"""Build V5 group-exclusive challenge/calibration data and optional locked holdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v5_challenge_dataset_service import RagV5ChallengeDatasetService  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v5.yaml")
    parser.add_argument("--locked-holdout", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8")) or {}
    paths = config["paths"]
    service = RagV5ChallengeDatasetService(
        project_root=PROJECT_ROOT,
        split_root=PROJECT_ROOT / paths["source_split_root"],
        output_root=PROJECT_ROOT / paths["v5_root"],
        locked_holdout_root=PROJECT_ROOT / paths["locked_holdout_root"],
        v4_locked_root=PROJECT_ROOT / paths["v4_locked_holdout_root"],
    )
    dev = service.build_development_sets(config)
    result = {
        "development": {
            "train_count": len(dev["train_rows"]),
            "challenge_count": len(dev["challenge_rows"]),
            "calibration_count": len(dev["calibration_rows"]),
            "strict_overlap_count": dev["leakage_report"]["strict_overlap_count"],
        }
    }
    if args.locked_holdout:
        holdout = service.build_locked_holdout(config)
        result["locked_holdout"] = {
            "status": holdout["status"],
            "count": len(holdout.get("locked_holdout_rows") or []),
            "strict_overlap_count": (holdout.get("leakage_report") or {}).get("strict_overlap_count"),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
