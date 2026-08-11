#!/usr/bin/env python
"""Build offline adversarial RAG training samples and train_v3 datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.adversarial_dataset_builder_service import AdversarialDatasetBuilderService  # noqa: E402


def _parse_limits(values: list[str]) -> dict[str, int]:
    limits: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --limit value: {value}")
        key, raw = value.split("=", 1)
        limits[key.strip()] = int(raw.strip())
    return limits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_adversarial_training_v2.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", action="append", default=[], help="Override category target, e.g. single_source_positive=10")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    service = AdversarialDatasetBuilderService(config_path=PROJECT_ROOT / args.config)
    result = service.build(dry_run=args.dry_run, category_limits=_parse_limits(args.limit))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
