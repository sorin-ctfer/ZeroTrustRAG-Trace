#!/usr/bin/env python
"""Build V4 hard negatives from local train records."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v4_hard_negative_service import rag_v4_hard_negative_service  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v4.yaml")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    split_root = PROJECT_ROOT / config["paths"]["source_split_root"]
    v4_root = PROJECT_ROOT / config["paths"]["v4_root"]
    rows = _read_jsonl(split_root / "train.jsonl")
    result = rag_v4_hard_negative_service.build(
        rows,
        config.get("hard_negative_targets") or {},
        source_split="train",
        generation_mode="train_record_derived_deterministic",
        sample_prefix="RAGV4HN",
    )
    _atomic_jsonl(v4_root / "hard_negatives.jsonl", result.samples)
    _atomic_json(v4_root / "hard_negative_summary.json", result.summary)
    print(json.dumps(result.summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
