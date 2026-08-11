#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT_DIR/runtime"

"$ROOT_DIR/start_backend.sh" > "$ROOT_DIR/runtime/backend.log" 2>&1 &
echo $! > "$ROOT_DIR/runtime/backend.pid"

"$ROOT_DIR/start_frontend.sh" > "$ROOT_DIR/runtime/frontend.log" 2>&1 &
echo $! > "$ROOT_DIR/runtime/frontend.pid"

echo "Backend:  http://${BACKEND_HOST:-127.0.0.1}:${BACKEND_PORT:-9001}"
echo "Frontend: http://${FRONTEND_HOST:-127.0.0.1}:${FRONTEND_PORT:-5173}"
echo "Logs:     $ROOT_DIR/runtime"
