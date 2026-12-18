#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${RUA_FLOW_ENV_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/rua-flow/env}"
if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
elif [[ -f "${ROOT}/.env" ]]; then
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
fi
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
PYTHON="${POLICY_PYTHON:-python3}"
cd "$ROOT"
exec env PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONPATH="$ROOT" \
  "$PYTHON" -m rua_flow.cli serve --mock "$@"
