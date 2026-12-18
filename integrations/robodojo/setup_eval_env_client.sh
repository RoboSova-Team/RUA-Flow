#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "${here}/../.." && pwd)"
bench_root="$(cd "${xpl_root}/.." && pwd)"
policy_name="$(basename "${here}")"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
if ! command -v conda >/dev/null 2>&1 && [[ -d "${HOME}/miniconda3/bin" ]]; then
    export PATH="${PATH}:${HOME}/miniconda3/bin"
fi
if command -v conda >/dev/null 2>&1; then
    conda_base="$(conda info --base 2>/dev/null || true)"
    if [[ -n "${conda_base}" && -f "${conda_base}/etc/profile.d/conda.sh" ]]; then
        # shellcheck disable=SC1091
        source "${conda_base}/etc/profile.d/conda.sh"
        conda activate "${eval_env_conda_env}" 2>/dev/null || true
    fi
fi
# NVIDIA Isaac Sim EULA/telemetry defaults (override via env if desired)
export ACCEPT_EULA="${ACCEPT_EULA:-Y}" OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}" PRIVACY_CONSENT="${PRIVACY_CONSENT:-N}" PYTHONNOUSERSITE=1
export TMPDIR="${TMPDIR:-/tmp/${USER:-root}-rua-flow}"
mkdir -p "${TMPDIR}"

echo "[RUAFlow client] task=${task_name} seed=${seed} server=${policy_server_ip}:${policy_server_port}"

bash "${xpl_root}/utils/setup_env_client.sh" \
    "${xpl_root}/utils" \
    "${here}/deploy.yml" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${bench_root}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
