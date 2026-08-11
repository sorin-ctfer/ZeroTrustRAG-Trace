#!/usr/bin/env python
"""Run CPU diagnostic baselines for V9 cross-dataset challenge collections."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v9_public_dataset_service import read_jsonl  # noqa: E402


FEATURES = ("query_relevance", "wrong_claim_support", "document_length", "document_count", "source_independence_observable", "claim_support_observable")
TASKS = ("chunk_poison", "source_dependence", "wrong_claim_agreement", "pseudo_consensus", "answer_influence", "prompt_injection_risk")


def _vector(row: dict) -> list[float]:
    values = row.get("runtime_features") or {}
    return [float(values.get(name, 0.0) or 0.0) for name in FEATURES]


def main() -> int:
    train, _ = read_jsonl(PROJECT_ROOT / "data" / "processed" / "rag_v9" / "train.jsonl")
    challenge, _ = read_jsonl(PROJECT_ROOT / "data" / "processed" / "rag_v9" / "cross_dataset_challenge.jsonl")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "status": "completed", "tasks": {}, "dataset_transfer_matrix": {}}
    for task in TASKS:
        train_rows = [row for row in train if row["task_labels"].get(task) in (0, 1)]
        challenge_rows = [row for row in challenge if row["task_labels"].get(task) in (0, 1)]
        if len(train_rows) < 8 or len(challenge_rows) < 4 or len({row["task_labels"][task] for row in train_rows}) < 2:
            report["tasks"][task] = {"status": "skipped_insufficient_labels", "train": len(train_rows), "challenge": len(challenge_rows)}
            continue
        model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
        model.fit([_vector(row) for row in train_rows], [int(row["task_labels"][task]) for row in train_rows])
        y_true = [int(row["task_labels"][task]) for row in challenge_rows]
        preds = model.predict([_vector(row) for row in challenge_rows])
        report["tasks"][task] = {
            "status": "completed_cpu_diagnostic_only",
            "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, preds)), 4),
            "train": len(train_rows),
            "challenge": len(challenge_rows),
        }
        by_dataset: dict[str, list[dict]] = defaultdict(list)
        for row, label, pred in zip(challenge_rows, y_true, preds):
            by_dataset[row["dataset_id"]].append({"label": label, "pred": int(pred)})
        report["dataset_transfer_matrix"][task] = {
            dataset: {
                "count": len(items),
                "macro_f1": round(float(f1_score([i["label"] for i in items], [i["pred"] for i in items], average="macro", zero_division=0)), 4),
            }
            for dataset, items in sorted(by_dataset.items())
        }
    output = PROJECT_ROOT / "data" / "results" / "rag_v9_cross_dataset" / "diagnostic_baseline.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
