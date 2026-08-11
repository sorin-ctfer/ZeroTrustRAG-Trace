#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

cd "$ROOT_DIR/frontend/dist"
exec python3 -m http.server "$FRONTEND_PORT" --bind "$FRONTEND_HOST"
