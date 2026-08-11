#!/usr/bin/env python
"""Convert audited local RAG datasets to the unified schema and grouped splits."""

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
    result = service.convert()
    summary = {
        "run_id": result.get("run_id"),
        "dataset_audit_stage": result.get("dataset_audit_stage"),
        "converted_record_count": result.get("converted_record_count"),
        "conversion_error_count": result.get("conversion_error_count"),
        "split_counts": result.get("split_counts"),
        "dataset_version": result.get("dataset_version"),
        "split_version": result.get("split_version"),
        "metrics": result.get("metrics"),
        "result_path": "data/results/dataset_audit/latest.json",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("metrics", {}).get("SevereLeakageCount", 1) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
