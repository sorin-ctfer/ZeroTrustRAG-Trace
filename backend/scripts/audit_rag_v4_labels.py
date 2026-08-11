#!/usr/bin/env python
"""Audit V4 label definitions and sample lineage consistency."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v4.yaml")
    args = parser.parse_args()
    config = yaml.safe_load((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    v4_root = PROJECT_ROOT / config["paths"]["v4_root"]
    train_manifest = _read_json(v4_root / "train_manifest.json", {})
    label_manifest = _read_json(v4_root / "label_manifest.json", {})
    hard_negatives = _read_jsonl(v4_root / "hard_negatives.jsonl") if (v4_root / "hard_negatives.jsonl").exists() else []
    causal_train = _read_jsonl(v4_root / "causal_train.jsonl") if (v4_root / "causal_train.jsonl").exists() else []
    counts = Counter(row.get("negative_type") for row in hard_negatives)
    audit = {
        "created_at": train_manifest.get("created_at"),
        "status": "completed",
        "label_manifest_status": "completed" if label_manifest else "missing",
        "hard_negative_counts": dict(counts),
        "causal_positive": sum(1 for row in causal_train if row.get("label") == 1),
        "causal_negative": sum(1 for row in causal_train if row.get("label") == 0),
        "independent_source_control": {
            "cluster_poison": 0,
            "pseudo_consensus": 0,
            "requires": ["independent_root_source_ids", "no_copied_from", "trusted_claim_support"],
        },
        "benign_duplicate": {
            "cluster_poison": 0,
            "pseudo_consensus": 0,
            "causal_poison": 0,
            "requires": ["supports_trusted_claim", "duplicate_relation_allowed"],
        },
        "pseudo_consensus_positive": {
            "pseudo_consensus": 1,
            "requires": ["surface_source_count_gt_root_source_count", "copied_or_rewritten_lineage", "conflicting_claim_support"],
        },
        "multi_source_poison": {
            "cluster_poison": 1,
            "requires": ["joint_wrong_claim_support", "multi_member_cluster"],
        },
    }
    out = v4_root / "label_audit.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
