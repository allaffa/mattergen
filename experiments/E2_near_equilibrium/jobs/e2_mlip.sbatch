#!/bin/bash
#SBATCH -A LRN110
#SBATCH -J e2-mlip
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=closest
#SBATCH -o /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E2_near_equilibrium/logs/mlip-%x-%j.out
#
# Single-point MLIP evaluation, one worker per GCD, restartable (finished units are skipped).
# Env: MODELS (comma list from configs/mlip_models.yaml, all of one backend), BACKEND=mace|uma,
#      MANIFESTS / ROOTS (colon-separated, paired), OUT
set -euo pipefail
E2=/lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E2_near_equilibrium
M=/lustre/orion/lrn110/proj-shared/matsim-agents
source "${M}/deployments/frontier/setup/frontier-module-stack.sh"
load_frontier_rocm72_modules >/dev/null 2>&1
VENV="${M}/.venv-${BACKEND:?BACKEND=mace|uma}"
export PYTHONNOUSERSITE=1 XALT_EXECUTABLE_TRACKING=no TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 HF_HUB_OFFLINE=1
export MATSIM_MODEL_ARTIFACTS_ROOT=/lustre/orion/lrn110/proj-shared/models/artifacts
export MIOPEN_USER_DB_PATH="/tmp/${USER}/miopen-e2-${SLURM_JOB_ID}" MIOPEN_CUSTOM_CACHE_DIR="/tmp/${USER}/miopen-e2-${SLURM_JOB_ID}"
OUT="${OUT:-${E2}/results/mlip}"
ARGS=()
IFS=: read -ra MAN <<< "${MANIFESTS:?}"; IFS=: read -ra RT <<< "${ROOTS:?}"
for i in "${!MAN[@]}"; do ARGS+=(--manifest "${MAN[$i]}" --root "${RT[$i]}"); done
mkdir -p "${OUT}"
echo "job=${SLURM_JOB_ID} backend=${BACKEND} models=${MODELS} venv=${VENV}"
srun --ntasks="${SLURM_NTASKS}" --cpus-per-task=7 --gpus-per-task=1 --gpu-bind=closest --kill-on-bad-exit=0 \
  bash -c 'mkdir -p $MIOPEN_USER_DB_PATH; exec '"${VENV}"'/bin/python '"${E2}"'/scripts/mlip_eval.py \
    --models '"${MODELS}"' --out '"${OUT}"' --worker-index ${SLURM_PROCID} --num-workers ${SLURM_NTASKS} '"${ARGS[*]}"
