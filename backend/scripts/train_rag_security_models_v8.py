#!/usr/bin/env python
"""Train V8 RAG security diagnostic candidates on the existing cross-distribution pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from scripts.run_rag_v6_cross_distribution_validation import RagSecurityV6ValidationRunner  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rag_model_training_v8.yaml")
    parser.add_argument("--consume-final-holdout", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runner = RagSecurityV6ValidationRunner(PROJECT_ROOT / args.config)
    result = runner.run(consume_final_holdout=args.consume_final_holdout, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
