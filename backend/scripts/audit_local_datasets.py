#!/usr/bin/env python
"""Audit local RAG dataset files without downloading or modifying sources."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.dataset_conversion_service import LocalDatasetGovernanceService  # noqa: E402


def main() -> int:
    service = LocalDatasetGovernanceService()
    result = service.audit()
    summary = {
        "run_id": result.get("run_id"),
        "audited_file_count": result.get("audited_file_count"),
        "classification_distribution": result.get("classification_distribution"),
        "metrics": result.get("metrics"),
        "result_path": "data/results/dataset_audit/latest.json",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
