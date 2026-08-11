#!/usr/bin/env python
"""Analyze frozen V3 false positives without reading final_test_v2 text."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v3_error_analysis_service import RagV3ErrorAnalysisService  # noqa: E402


def main() -> int:
    result = RagV3ErrorAnalysisService().analyze()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
