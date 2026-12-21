#!/usr/bin/env bash
# Source this file on ALCF Aurora: loads the frameworks module and the MatterGen venv
# (built by installation_scripts/setup_mattergen_env_aurora.sh).
E1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "${E1_ROOT}/../.." && pwd)"
export E1_ROOT REPO_ROOT
VENV="${MATTERGEN_VENV:-/lus/flare/projects/HydraGNN/mlupopa/MatterGen-Installation-Aurora/mattergen_venv}"

source "${REPO_ROOT}/installation_scripts/module-to-load-aurora.sh" >/dev/null 2>&1
source "${VENV}/bin/activate"

export PYTHONNOUSERSITE=1
export PYTHONPATH="${REPO_ROOT}:${E1_ROOT}/scripts:${E1_ROOT}/.pydeps"
export MPLBACKEND=Agg
export MPLCONFIGDIR="/tmp/${USER}/mpl-e1"
export XDG_CACHE_HOME="/tmp/${USER}/xdg-e1"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export TMPDIR=/tmp
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"
