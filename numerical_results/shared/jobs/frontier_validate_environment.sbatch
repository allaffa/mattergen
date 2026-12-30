#!/bin/bash
#SBATCH -A LRN110
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=closest
#SBATCH -t 00:30:00
#SBATCH -C nvme

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
OUT="${OUT:-${REPO_ROOT}/numerical_results/shared/hardware_metadata/frontier/${SLURM_JOB_ID}}"
mkdir -p "${OUT}"
export REPO_ROOT RUN_ENV_VALIDATION=1 MATTERGEN_HARDWARE_METADATA_DIR="${OUT}"
exec bash "${REPO_ROOT}/job-frontier-mattergen-train-rocm711.sh"
