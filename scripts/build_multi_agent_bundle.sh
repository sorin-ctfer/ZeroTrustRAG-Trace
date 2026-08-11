#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
BUNDLE_NAME="zyjd_multi_agent_${STAMP}"
OUT_BASE="$ROOT_DIR/package/multi_agent_dist"
OUT_DIR="$OUT_BASE/$BUNDLE_NAME"
API_BASE="${VITE_API_BASE:-http://127.0.0.1:9001/api}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ -x "$ROOT_DIR/backend/.venv/bin/python" ]; then
  PYTHON_BIN="$ROOT_DIR/backend/.venv/bin/python"
fi

mkdir -p "$OUT_DIR/backend/app/data" "$OUT_DIR/frontend" "$OUT_DIR/data/public_datasets/converted" "$OUT_DIR/data/processed" "$OUT_DIR/data/manifests" "$OUT_DIR/docs" "$OUT_DIR/configs" "$OUT_DIR/scripts"

echo "[1/6] Build frontend with VITE_API_BASE=$API_BASE"
(
  cd "$ROOT_DIR/frontend"
  VITE_API_BASE="$API_BASE" npm run build
)

echo "[2/6] Copy backend service"
cp -a "$ROOT_DIR/backend/app/__init__.py" "$OUT_DIR/backend/app/"
cp -a "$ROOT_DIR/backend/app/main.py" "$OUT_DIR/backend/app/"
for dir in core models repositories routers services utils; do
  if [ -d "$ROOT_DIR/backend/app/$dir" ]; then
    cp -a "$ROOT_DIR/backend/app/$dir" "$OUT_DIR/backend/app/"
  fi
done
cp -a "$ROOT_DIR/backend/requirements.txt" "$OUT_DIR/backend/"
cp -a "$ROOT_DIR/backend/README.md" "$OUT_DIR/backend/"
cp -a "$ROOT_DIR/backend/.env.example" "$OUT_DIR/backend/"
if [ -d "$ROOT_DIR/backend/alembic" ]; then
  cp -a "$ROOT_DIR/backend/alembic" "$OUT_DIR/backend/"
fi
if [ -d "$ROOT_DIR/backend/scripts" ]; then
  cp -a "$ROOT_DIR/backend/scripts" "$OUT_DIR/backend/"
fi
if [ -f "$ROOT_DIR/alembic.ini" ]; then
  cp -a "$ROOT_DIR/alembic.ini" "$OUT_DIR/"
fi

echo "[3/6] Copy runtime data and dataset assets"
for dir in demo_cases web_cases reports model_artifacts; do
  if [ -d "$ROOT_DIR/backend/app/data/$dir" ]; then
    cp -a "$ROOT_DIR/backend/app/data/$dir" "$OUT_DIR/backend/app/data/"
  fi
done
for file in \
  external_trusted_chunks.json \
  poison_samples.json \
  rag_training_datasets.json \
  rag_security_store.json \
  knowledge_store.json \
  interactive_chunks.json; do
  if [ -f "$ROOT_DIR/backend/app/data/$file" ]; then
    cp -a "$ROOT_DIR/backend/app/data/$file" "$OUT_DIR/backend/app/data/"
  fi
done

cp -a "$ROOT_DIR/data/processed/attack_simulator_acceptance_samples.jsonl" "$OUT_DIR/data/processed/"
cp -a "$ROOT_DIR/data/manifests/attack_simulator_sample_manifest.json" "$OUT_DIR/data/manifests/"
for file in dataset_manifest.json schema_mapping.json data_version.json conversion_report.json; do
  if [ -f "$ROOT_DIR/data/manifests/$file" ]; then
    cp -a "$ROOT_DIR/data/manifests/$file" "$OUT_DIR/data/manifests/"
  fi
done
for file in safe_rag_nctd.jsonl rgb_zh_fact.jsonl poisonedrag.jsonl ragtruth.jsonl alce.jsonl agentdojo.jsonl cfever.jsonl; do
  if [ -f "$ROOT_DIR/data/public_datasets/converted/$file" ]; then
    cp -a "$ROOT_DIR/data/public_datasets/converted/$file" "$OUT_DIR/data/public_datasets/converted/"
  fi
done
if [ -d "$ROOT_DIR/configs" ]; then
  cp -a "$ROOT_DIR/configs/." "$OUT_DIR/configs/"
fi

echo "[4/6] Copy frontend service and docs"
cp -a "$ROOT_DIR/frontend/dist" "$OUT_DIR/frontend/"
cp -a "$ROOT_DIR/frontend/src" "$OUT_DIR/frontend/"
cp -a "$ROOT_DIR/frontend/index.html" "$OUT_DIR/frontend/"
cp -a "$ROOT_DIR/frontend/package.json" "$OUT_DIR/frontend/"
cp -a "$ROOT_DIR/frontend/package-lock.json" "$OUT_DIR/frontend/"
cp -a "$ROOT_DIR/frontend/vite.config.ts" "$OUT_DIR/frontend/"
for file in tsconfig.json tsconfig.app.json tsconfig.node.json README.md; do
  if [ -f "$ROOT_DIR/frontend/$file" ]; then
    cp -a "$ROOT_DIR/frontend/$file" "$OUT_DIR/frontend/"
  fi
done

if [ -f "$ROOT_DIR/README.md" ]; then
  cp -a "$ROOT_DIR/README.md" "$OUT_DIR/docs/project_README.md"
fi
for file in deployment.md api.md multi_agent_integration.md; do
  if [ -f "$ROOT_DIR/docs/$file" ]; then
    cp -a "$ROOT_DIR/docs/$file" "$OUT_DIR/docs/"
  fi
done
if [ -f "$ROOT_DIR/docker-compose.yml" ]; then
  cp -a "$ROOT_DIR/docker-compose.yml" "$OUT_DIR/"
fi
cp -a "$ROOT_DIR/package/multi_agent_templates/." "$OUT_DIR/"
chmod +x "$OUT_DIR"/*.sh
cp -a "$ROOT_DIR/scripts/build_multi_agent_bundle.sh" "$OUT_DIR/scripts/"

echo "[5/6] Export OpenAPI and bundle metadata"
PYTHONPATH="$ROOT_DIR/backend" "$PYTHON_BIN" - "$OUT_DIR" "$API_BASE" "$STAMP" <<'PY'
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
api_base = sys.argv[2]
stamp = sys.argv[3]

from app.main import app

(out_dir / "openapi.json").write_text(
    json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
(out_dir / "bundle_manifest.json").write_text(
    json.dumps(
        {
            "bundle": "zyjd_multi_agent",
            "build_timestamp": stamp,
            "frontend_api_base": api_base,
            "backend_default": "http://127.0.0.1:9001",
            "frontend_default": "http://127.0.0.1:5173",
            "agent_manifest": "agent_manifest.json",
            "openapi": "openapi.json",
            "docs": [
                "README.md",
                "docs/project_README.md",
                "docs/deployment.md",
                "docs/api.md",
                "docs/multi_agent_integration.md",
            ],
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY

echo "[6/6] Create archive"
ARCHIVE="$OUT_BASE/${BUNDLE_NAME}.tar.gz"
tar -czf "$ARCHIVE" -C "$OUT_BASE" "$BUNDLE_NAME"

echo "Bundle directory: $OUT_DIR"
echo "Archive: $ARCHIVE"
