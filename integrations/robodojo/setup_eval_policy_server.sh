#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
policy_gpu_id=${7}
policy_conda_env=${8}
policy_server_port=${9}
policy_server_host=${10:-"localhost"}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
real_here="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
rua_root="$(cd "${real_here}/../.." && pwd)"
xpl_root="$(cd "${here}/../.." && pwd)"
bench_root="$(cd "${xpl_root}/.." && pwd)"
policy_name="$(basename "${here}")"

echo "[RUAFlow server] task=${task_name} seed=${seed} port=${policy_server_port}"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

if [[ -f "${policy_conda_env}/bin/activate" && ! -d "${policy_conda_env}/conda-meta" ]]; then
    # shellcheck disable=SC1090
    source "${policy_conda_env}/bin/activate"
else
    if command -v conda >/dev/null 2>&1; then
        conda_base="$(conda info --base)"
    elif [[ -d "${HOME}/miniconda3" ]]; then
        conda_base="${HOME}/miniconda3"
        export PATH="${conda_base}/bin:${PATH}"
    else
        echo "[RUAFlow server] conda not found" >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "${conda_base}/etc/profile.d/conda.sh"
    conda activate "${policy_conda_env}"
fi

exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH="${bench_root}:${rua_root}${PYTHONPATH:+:${PYTHONPATH}}" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    python "${xpl_root}/setup_policy_server.py" \
        --config_path "${here}/deploy.yml" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}" \
            gpu_id="${policy_gpu_id}"
