#!/usr/bin/env python
"""Build V9 public-data-derived collections without downloading anything."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v9_public_dataset_service import RagV9PublicDatasetService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "rag_model_training_v9.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}
    service = RagV9PublicDatasetService(PROJECT_ROOT)
    audit = service.audit()
    built = service.build_training_set(config=config)
    summary = {
        "audit_status": audit["status"],
        "manifest": built["manifest"],
        "leakage_report": built["leakage_report"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if built["leakage_report"]["strict_overlap_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
