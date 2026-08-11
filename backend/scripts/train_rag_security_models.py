#!/usr/bin/env python
"""Train offline RAG security models on fixed splits and register shadow candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_security_training_service import RagSecurityTrainingService  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_training.yaml")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--models", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    service = RagSecurityTrainingService(config_path=PROJECT_ROOT / args.config)
    if args.models:
        service.config["algorithms"] = [item.strip() for item in args.models.split(",") if item.strip()]
    if args.output_dir:
        service.result_root = PROJECT_ROOT / args.output_dir
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()] or None
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()] or None
    result = service.run(tasks=tasks, seeds=seeds, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
