#!/usr/bin/env python
"""Audit task-level label readiness for fixed RAG security splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_training_label_service import rag_training_label_service  # noqa: E402


def main() -> int:
    result = rag_training_label_service.prepare_task_datasets()
    report = result["label_readiness"]
    print(json.dumps({
        "dataset_version": report.get("dataset_version"),
        "split_version": report.get("split_version"),
        "task_status": {task: data["status"] for task, data in report["tasks"].items()},
        "output": "data/training/rag_security/label_readiness_report.json",
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
