#!/usr/bin/env python
"""Diagnose cluster/pseudo validation versus diagnostic-test distribution shift."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_model_tuning_v2_service import RagModelTuningV2Service  # noqa: E402


def main() -> int:
    result = RagModelTuningV2Service().diagnose_distribution_shift()
    print(json.dumps({
        "status": "completed",
        "output": "data/results/rag_training/diagnostics/distribution_shift_report.json",
        "answers": result.get("answers", {}),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
