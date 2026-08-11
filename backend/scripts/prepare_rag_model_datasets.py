#!/usr/bin/env python
"""Build task-level RAG security model datasets from frozen splits."""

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
    manifest = result["task_dataset_manifest"]
    print(json.dumps({
        "dataset_version": manifest.get("dataset_version"),
        "split_version": manifest.get("split_version"),
        "tasks": manifest.get("tasks"),
        "output": "data/training/rag_security/task_dataset_manifest.json",
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
