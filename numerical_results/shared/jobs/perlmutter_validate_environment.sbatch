#!/bin/bash
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:30:00

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
VENV="${MATTERGEN_VENV:-${SCRATCH:?set SCRATCH}/mattergen-venvs/mattergen}"
OUT="${OUT:-${REPO_ROOT}/numerical_results/shared/hardware_metadata/perlmutter/${SLURM_JOB_ID}}"
mkdir -p "${OUT}"
source "${REPO_ROOT}/installation_scripts/module-to-load-perlmutter.sh"
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO_ROOT}" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export MATTERGEN_BACKEND=nccl OMP_NUM_THREADS=16
export MATTERGEN_HARDWARE_METADATA_DIR="${OUT}"
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)" MASTER_PORT="${MASTER_PORT:-29500}"
srun --ntasks=4 --ntasks-per-node=4 --cpus-per-task=16 --gpus-per-task=1 \
  python "${REPO_ROOT}/numerical_results/shared/scripts/validate_environment.py"
