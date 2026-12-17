#!/bin/bash
#SBATCH -A LRN110
#SBATCH -J e1-gen
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=closest
#SBATCH --network=disable_rdzv_get
#SBATCH -o /lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E1_chemical_fidelity/logs/gen-%x-%j.out
#
# Independent-worker generation job for E1 (no inter-GPU communication).
# Each srun task owns one GCD and pulls (campaign, system, batch) work units from a shared queue.
# Re-submitting the same job resumes: committed batches are skipped, stale claims are taken over.
#
# Environment overrides:
#   CAMPAIGNS, PLAN_CONFIG, PLAN_CSV, RESULTS_ROOT, SYSTEMS, RETRY_FAILED=1, STALE_SECONDS
set -euo pipefail
E1_ROOT="${E1_ROOT:-/lustre/orion/lrn110/world-shared/mlupopa/MatterGen/mattergen/experiments/E1_chemical_fidelity}"
source "${E1_ROOT}/scripts/env.sh"

CAMPAIGNS="${CAMPAIGNS:-C1_mattergen,C2_chemforcegen}"
export E1_SYSTEM_SET="${E1_SYSTEM_SET:-E1}"
if [[ "${E1_SYSTEM_SET}" == "E1" ]]; then
  WORK="${E1_ROOT}"; DEFAULT_SYSTEMS="M1,M2,M3,M4,M5,M6,M7,M8"
else
  WORK="${E1_ROOT}/ood"; DEFAULT_SYSTEMS="O1,O2,O3,O4,O5,O6,O7,O8,I1,I2,I3,I4"
fi
PLAN_CONFIG="${PLAN_CONFIG:-${WORK}/configs/plan_config_${E1_SYSTEM_SET}.json}"
PLAN_CSV="${PLAN_CSV:-${WORK}/configs/sample_plan_${E1_SYSTEM_SET}.csv}"
RESULTS_ROOT="${RESULTS_ROOT:-${WORK}/results}"
SYSTEMS="${SYSTEMS:-${DEFAULT_SYSTEMS}}"
STALE_SECONDS="${STALE_SECONDS:-1800}"
EXTRA=""
[[ "${RETRY_FAILED:-0}" == "1" ]] && EXTRA="--retry-failed"

mkdir -p "${RESULTS_ROOT}/_provenance"
echo "SLURM_JOB_ID=${SLURM_JOB_ID} nodes=${SLURM_JOB_NUM_NODES} ntasks=${SLURM_NTASKS}"
echo "campaigns=${CAMPAIGNS} results=${RESULTS_ROOT}"
echo "git_commit=$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "$(date -Is) job ${SLURM_JOB_ID} nodes=${SLURM_JOB_NUM_NODES} ntasks=${SLURM_NTASKS} campaigns=${CAMPAIGNS}" >> "${RESULTS_ROOT}/_provenance/jobs.log"

srun --ntasks="${SLURM_NTASKS}" --ntasks-per-node=8 --cpus-per-task=7 --gpus-per-task=1 --gpu-bind=closest --kill-on-bad-exit=0 \
  bash -c '
    export OMP_NUM_THREADS=7
    export MPLCONFIGDIR="/tmp/${USER}/mpl-e1-${SLURM_JOB_ID}-${SLURM_LOCALID}"
    mkdir -p "$MPLCONFIGDIR"
    exec python '"${E1_ROOT}"'/scripts/run_generation.py \
      --plan-config '"${PLAN_CONFIG}"' --plan-csv '"${PLAN_CSV}"' --results-root '"${RESULTS_ROOT}"' \
      --campaigns '"${CAMPAIGNS}"' --systems '"${SYSTEMS}"' \
      --worker-index ${SLURM_PROCID} --num-workers '"${SLURM_NTASKS}"' --stale-seconds '"${STALE_SECONDS}"' '"${EXTRA}"'
  '
