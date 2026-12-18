#!/usr/bin/env bash
# Manage the optional local Valen-Decision-1.5-2B service (Valen-Team/Valen-Decision-1.5-2B).
# Note: rua_flow/services/valen_server.py uses trust_remote_code=True (required by upstream); load trusted checkpoints only.
# Usage:
#   bash scripts/valen_service.sh start [GPU=0] [PORT=18310]
#   bash scripts/valen_service.sh stop [PORT]
#   bash scripts/valen_service.sh status [PORT]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMD="${1:-status}"
VALEN_PYTHON="${VALEN_PYTHON:-$(command -v python3 || echo python3)}"
MODEL_PATH="${VALEN_MODEL_PATH:-${ROOT}/models/Valen-Decision-1.5-2B}"
LOG_DIR="${ROOT}/logs"
CACHE_DIR="${VALEN_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/rua-flow}"
mkdir -p "${LOG_DIR}" "${CACHE_DIR}/tmp" "${CACHE_DIR}/huggingface"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

case "${CMD}" in
  start)
    GPU="${2:-0}"
    PORT="${3:-18310}"
    PID_FILE="${LOG_DIR}/valen_${PORT}.pid"
    LOG_FILE="${LOG_DIR}/valen_${PORT}.log"
    if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[valen] already running on 127.0.0.1:${PORT}"
      curl -sf "http://127.0.0.1:${PORT}/health"; echo
      exit 0
    fi
    if [[ ! -x "${VALEN_PYTHON}" ]]; then
      echo "[valen] missing python: ${VALEN_PYTHON}" >&2; exit 1
    fi
    if [[ ! -d "${MODEL_PATH}" ]]; then
      echo "[valen] missing model dir: ${MODEL_PATH}" >&2; exit 1
    fi
    echo "[valen] starting GPU=${GPU} port=${PORT} model=${MODEL_PATH} -> ${LOG_FILE}"
    nohup env \
      PYTHONUNBUFFERED=1 \
      PYTHONNOUSERSITE=1 \
      CUDA_VISIBLE_DEVICES="${GPU}" \
      TMPDIR="${CACHE_DIR}/tmp" \
      HF_HOME="${CACHE_DIR}/huggingface" \
      HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
      TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
      "${VALEN_PYTHON}" "${ROOT}/rua_flow/services/valen_server.py" \
        --model "${MODEL_PATH}" \
        --host 127.0.0.1 \
        --port "${PORT}" \
        --pid-file "${PID_FILE}" \
        > "${LOG_FILE}" 2>&1 < /dev/null &
    for i in $(seq 1 120); do
      if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "[valen] ready after ${i}s:"
        curl -sf "http://127.0.0.1:${PORT}/health"; echo
        exit 0
      fi
      if ! kill -0 "$!" 2>/dev/null; then
        echo "[valen] exited early; tail of ${LOG_FILE}:" >&2
        tail -n 40 "${LOG_FILE}" >&2
        exit 1
      fi
      sleep 1
    done
    echo "[valen] timeout waiting for 127.0.0.1:${PORT}; tail of ${LOG_FILE}:" >&2
    tail -n 40 "${LOG_FILE}" >&2
    exit 1
    ;;
  stop)
    PORT="${2:-18310}"
    PID_FILE="${LOG_DIR}/valen_${PORT}.pid"
    if [[ -f "${PID_FILE}" ]]; then
      PID="$(cat "${PID_FILE}")"
      if kill -0 "${PID}" 2>/dev/null; then
        kill "${PID}" && sleep 1
        kill -9 "${PID}" 2>/dev/null || true
        echo "[valen] stopped pid ${PID} (port ${PORT})"
      fi
      rm -f "${PID_FILE}"
    else
      echo "[valen] no pid file for port ${PORT}"
    fi
    ;;
  status)
    PORT="${2:-18310}"
    if curl -sf --max-time 2 "http://127.0.0.1:${PORT}/health"; then
      echo
    else
      echo "[valen] not running on 127.0.0.1:${PORT}"
      exit 1
    fi
    ;;
  *)
    echo "Usage: $0 {start [GPU] [PORT] | stop [PORT] | status [PORT]}" >&2
    exit 2
    ;;
esac
