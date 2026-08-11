#!/usr/bin/env python
"""Audit the six already-downloaded public datasets for V9."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v9_public_dataset_service import rag_v9_public_dataset_service  # noqa: E402


def main() -> int:
    report = rag_v9_public_dataset_service.audit()
    print(json.dumps({
        "status": report["status"],
        "dataset_count": report["dataset_count"],
        "missing_datasets": report["missing_datasets"],
        "records": {
            key: value["parsable_record_count"]
            for key, value in report["datasets"].items()
        },
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
