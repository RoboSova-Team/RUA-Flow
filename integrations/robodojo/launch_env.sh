# Sourced by the RoboDojo launchers. Leave Isaac Sim license acceptance to the caller.
export PRIVACY_CONSENT="${PRIVACY_CONSENT:-N}" PYTHONNOUSERSITE=1

# TMPDIR may be shared, e.g. /tmp. Only create and remove our own private directory.
rua_tmp_parent="${TMPDIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/rua-flow/tmp}"
if [[ "${rua_tmp_parent}" != /* ]]; then
    rua_tmp_parent="${PWD}/${rua_tmp_parent}"
fi
mkdir -p -- "${rua_tmp_parent}"
rua_run_tmp="$(mktemp -d "${rua_tmp_parent%/}/rua-flow.XXXXXXXX")"
readonly rua_run_tmp
trap 'rm -rf -- "${rua_run_tmp}"' EXIT
export TMPDIR="${rua_run_tmp}"
