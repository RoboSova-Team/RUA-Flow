#!/usr/bin/env bash
# Launch the standalone RUA-Flow Replay & Compare viewer (Python 3 stdlib only, no GPU).
# Usage: bash scripts/run_viewer.sh [PORT] [extra viewer flags...]
# Example: bash scripts/run_viewer.sh 18766 --logs ./logs --eval-dir ./RoboDojo
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${1:-${RUA_FLOW_VIEWER_PORT:-7873}}"
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
  shift
fi
PYTHON="${POLICY_PYTHON:-python3}"
if [[ ! -x "$PYTHON" ]] && ! command -v "$PYTHON" >/dev/null 2>&1; then
  PYTHON="python3"
fi
echo "[RUA-Flow] Viewer: http://127.0.0.1:${PORT}/  (tunnel: ssh -L ${PORT}:127.0.0.1:${PORT} <host>)"
exec env PYTHONUNBUFFERED=1 PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "$PYTHON" -u -m rua_flow.viewer.server --host 127.0.0.1 --port "${PORT}" "$@"
