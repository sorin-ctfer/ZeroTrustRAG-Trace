#!/usr/bin/env python
"""Prepare CFEVER as a future frozen-model external challenge only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.rag_v9_seed42_training_lib import prepare_cfever_splits  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-safe CFEVER external challenge splits.")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data/public_datasets/converted/cfever.jsonl")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "data/processed/cfever_v9")
    args = parser.parse_args()
    print(json.dumps(prepare_cfever_splits(input_path=args.input, output_root=args.output_root), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
