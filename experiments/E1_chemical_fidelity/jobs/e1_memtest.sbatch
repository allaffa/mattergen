#!/bin/bash
#SBATCH -A LRN110
#SBATCH -J e1-memtest
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --network=disable_rdzv_get
#SBATCH -o /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E1_chemical_fidelity/logs/memtest-%j.out
# Memory-capacity and throughput test on one MI250X GCD (worst-case 20-atom batches).
set -euo pipefail
E1_ROOT="${E1_ROOT:-/lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E1_chemical_fidelity}"
source "${E1_ROOT}/scripts/env.sh"
srun -n1 --gpus-per-task=1 python "${E1_ROOT}/scripts/memtest.py" --campaign "${CAMPAIGN:-C2_chemforcegen}" \
  --batch-sizes "${BATCH_SIZES:-50,100,125,200,250,500}" --n-steps 10 --out "${E1_ROOT}/logs/memtest_${SLURM_JOB_ID}.json"
