#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-9001}"

cd "$ROOT_DIR/backend"
if [ -f ".venv/bin/activate" ]; then
  . .venv/bin/activate
fi

exec python -m uvicorn app.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT"
