#!/usr/bin/env bash
# Source this file: sets up the Frontier ROCm 7.1.1 modules and the packed-lustre MatterGen env.
E1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${E1_ROOT}/../.." && pwd)"
export E1_ROOT REPO_ROOT
ENV_PREFIX="${MATTERGEN_ENV_PATH:-/lustre/orion/lrn110/proj-shared/${USER}/envs/mattergen-rocm711}"

unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE CONDA_PYTHON_EXE CONDA_PROMPT_MODIFIER 2>/dev/null || true
unset PYTHONHOME 2>/dev/null || true
source "${REPO_ROOT}/installation_scripts/module-to-load-frontier-rocm711.sh" >/dev/null 2>&1

export PATH="${ENV_PREFIX}/bin:${PATH}"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}:${E1_ROOT}/scripts:${E1_ROOT}/.pydeps"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/${USER}/mpl-e1"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/${USER}/xdg-e1"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export MIOPEN_DISABLE_CACHE=1
export MIOPEN_USER_DB_PATH="/tmp/${USER}/miopen-e1-${SLURM_JOB_ID:-login}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${MIOPEN_USER_DB_PATH}"
