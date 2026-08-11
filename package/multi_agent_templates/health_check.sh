#!/usr/bin/env bash
set -euo pipefail

BACKEND_URL="http://${BACKEND_HOST:-127.0.0.1}:${BACKEND_PORT:-9001}"
FRONTEND_URL="http://${FRONTEND_HOST:-127.0.0.1}:${FRONTEND_PORT:-5173}"

python3 - "$BACKEND_URL" "$FRONTEND_URL" <<'PY'
import sys
import urllib.request

backend, frontend = sys.argv[1:3]
for url in (f"{backend}/api/health", f"{backend}/api/agent/manifest", frontend):
    with urllib.request.urlopen(url, timeout=10) as response:
        print(response.status, url)
PY
