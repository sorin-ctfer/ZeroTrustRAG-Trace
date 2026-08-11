#!/usr/bin/env python
"""Diagnose V4 validation easy-bias before V5 training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_validation_distribution_audit_service import RagValidationDistributionAuditService  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-root", default="data/training/rag_security/v4")
    parser.add_argument("--output-root", default="data/results/rag_v5_distribution_audit")
    parser.add_argument("--v4-latest", default="data/results/rag_v4_training/latest.json")
    parser.add_argument("--v4-locked-root", default="data/evaluation/rag_v4_locked_holdout")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    service = RagValidationDistributionAuditService(
        v4_root=PROJECT_ROOT / args.v4_root,
        output_root=PROJECT_ROOT / args.output_root,
        v4_latest_path=PROJECT_ROOT / args.v4_latest,
        v4_locked_root=PROJECT_ROOT / args.v4_locked_root,
    )
    result = service.analyze()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
