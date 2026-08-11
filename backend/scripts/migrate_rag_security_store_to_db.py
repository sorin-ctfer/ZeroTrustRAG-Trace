"""Initialize and migrate the RAG security runtime database.

Examples:
    python backend/scripts/migrate_rag_security_store_to_db.py --init-db
    python backend/scripts/migrate_rag_security_store_to_db.py --import-json --validate
    python backend/scripts/migrate_rag_security_store_to_db.py --export-json data/backups/rag_security_store.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.database import DATABASE_URL, init_db  # noqa: E402
from app.services.json_store_import_export_service import json_store_import_export_service  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate legacy RAG JSON store to SQL database.")
    parser.add_argument("--init-db", action="store_true", help="Create database tables.")
    parser.add_argument("--import-json", action="store_true", help="Import the legacy JSON store.")
    parser.add_argument("--validate", action="store_true", help="Validate DB counts and document hashes against JSON.")
    parser.add_argument("--source", default=None, help="Legacy JSON source path.")
    parser.add_argument("--export-json", default=None, help="Export current DB contents to JSON path.")
    args = parser.parse_args()

    output: dict[str, object] = {"database_url": DATABASE_URL}
    if args.init_db or args.import_json or args.validate or args.export_json:
        init_db()
        output["init_db"] = "completed"
    if args.import_json:
        output["import_json"] = json_store_import_export_service.import_legacy_json(args.source)
    if args.validate:
        output["validation"] = json_store_import_export_service.validate_against_json(args.source)
    if args.export_json:
        output["export_json"] = json_store_import_export_service.export_json(args.export_json)
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
