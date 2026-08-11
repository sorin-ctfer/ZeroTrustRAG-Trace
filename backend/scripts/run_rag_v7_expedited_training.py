#!/usr/bin/env python
"""Deterministic local steps around the expedited multi-agent workflow."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.rag_v7_expedited_training_service import RagV7ExpeditedTrainingService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "build-blind", "agreement", "build-adjudication", "freeze", "audit", "status"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    service = RagV7ExpeditedTrainingService(args.root) if args.root else RagV7ExpeditedTrainingService()
    actions = {
        "init": service.initialize,
        "build-blind": service.build_blind_packets,
        "agreement": service.agreement,
        "build-adjudication": service.build_adjudication_packet,
        "freeze": service.freeze_training_labels,
        "audit": service.leakage_audit,
        "status": service.status,
    }
    print(json.dumps(actions[args.command](), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
