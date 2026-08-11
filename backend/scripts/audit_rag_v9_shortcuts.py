#!/usr/bin/env python
"""Run pre-training shortcut baselines on V9 challenge data."""

from __future__ import annotations

import json
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v9_public_dataset_service import RagV9PublicDatasetService, read_jsonl  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run V9 pre-training shortcut baselines.")
    parser.add_argument("--train", default=str(PROJECT_ROOT / "data" / "processed" / "rag_v9" / "train.jsonl"))
    parser.add_argument(
        "--challenge",
        default=str(PROJECT_ROOT / "data" / "processed" / "rag_v9" / "cross_dataset_challenge.jsonl"),
    )
    args = parser.parse_args()
    service = RagV9PublicDatasetService(PROJECT_ROOT)
    train, _ = read_jsonl(Path(args.train))
    challenge, _ = read_jsonl(Path(args.challenge))
    report = service.shortcut_audit(train, challenge)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
