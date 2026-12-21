#!/usr/bin/env bash
# Launch RoboDojo + headless RUA-Flow (default: stack_blocks, seed 0, GPU 0, live, demo + robot-local).
# Usage:
#   bash scripts/run_robodojo.sh [TASK] [SEED] [GPU]
# Optional env vars:
#   RUA_FLOW_ENV_FILE=~/.config/rua-flow/env  (keep secrets outside the repo)
#   RUA_FLOW_MODE=live|dry-run
#   RUA_FLOW_PROVIDER=demo|openai-compatible:<model>|...
#   RUA_FLOW_DECIDER=robot-local|valen:Valen-Decision-1.5-2B|jev:jev-latest|...
#   RUA_FLOW_PORT=18765
#   RUA_FLOW_DISABLE_SERVER=0|1
#   RUA_FLOW_SAM3_URL=http://127.0.0.1:18400
#   RUA_FLOW_AUTO_START=0|1
#   RUA_FLOW_AUTO_FINISH=0|1
set -euo pipefail

TARGET_POLICY="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${TARGET_POLICY}/../.." && pwd)"
# The headless runner already loaded the file before applying CLI overrides.
if [[ "${RUA_FLOW_CONFIG_LOADED:-0}" != 1 ]]; then
  ENV_FILE="${RUA_FLOW_ENV_FILE:-${XDG_CONFIG_HOME:-$HOME/.config}/rua-flow/env}"
  if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
  elif [[ -f "${ROOT}/pyproject.toml" && -f "${ROOT}/.env" ]]; then
    # shellcheck disable=SC1091
    source "${ROOT}/.env"
  fi
fi

TASK="${1:-stack_blocks}"
SEED="${2:-0}"
GPU="${3:-0}"
ROBODOJO_ROOT="${ROBODOJO_ROOT:-${ROOT}/../RoboDojo}"
export HEXASHELL_ROOT="${HEXASHELL_ROOT:-${ROOT}/../HexaShell}"
POLICY_ENV="${POLICY_ENV:-hexashell}"
EVAL_ENV="${EVAL_ENV:-RoboDojo}"

export RUA_FLOW_SAM3_URL="${RUA_FLOW_SAM3_URL:-http://127.0.0.1:18400}"
export RUA_FLOW_MODE="${RUA_FLOW_MODE:-live}"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
if ! command -v conda >/dev/null 2>&1 && [[ -d "${HOME}/miniconda3/bin" ]]; then
  export PATH="${PATH}:${HOME}/miniconda3/bin"
fi
# shellcheck source=integrations/robodojo/launch_env.sh
source "${TARGET_POLICY}/launch_env.sh"

LINK="${ROBODOJO_ROOT}/XPolicyLab/policy/RUAFlow"
if [[ -L "${LINK}" || -e "${LINK}" ]]; then
  CUR_TARGET="$(readlink -f "${LINK}")"
  if [[ "${CUR_TARGET}" != "${TARGET_POLICY}" ]]; then
    echo "[ERROR] ${LINK} points to ${CUR_TARGET}, not ${TARGET_POLICY}." >&2
    echo "[ERROR] Point ROBODOJO_ROOT to your own RoboDojo checkout instead of another user's directory." >&2
    exit 1
  fi
else
  if [[ ! -d "${ROBODOJO_ROOT}/XPolicyLab/policy" ]]; then
    echo "[ERROR] Missing ${ROBODOJO_ROOT}/XPolicyLab/policy. Set ROBODOJO_ROOT to your RoboDojo checkout." >&2
    exit 1
  fi
  ln -s "${TARGET_POLICY}" "${LINK}"
fi

cd "${ROBODOJO_ROOT}"
# Keep the launcher alive to clean up its private TMPDIR on exit.
bash scripts/robodojo.sh eval \
  --policy-dir "${LINK}" \
  --task "${TASK}" \
  --ckpt no-checkpoint \
  --policy-env "${POLICY_ENV}" \
  --eval-env "${EVAL_ENV}" \
  --env-cfg arx_x5 \
  --action-type joint \
  --seed "${SEED}" \
  --policy-gpu "${GPU}" \
  --env-gpu "${GPU}" \
  --eval-num 1
