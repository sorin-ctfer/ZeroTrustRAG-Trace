#!/usr/bin/env python
"""Generate offline four-way counterfactual labels for v2 CausalVerifierModel."""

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
    result = RagModelTuningV2Service().generate_counterfactual_labels()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
