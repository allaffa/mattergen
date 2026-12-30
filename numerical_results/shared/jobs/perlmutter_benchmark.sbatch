#!/bin/bash
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH -t 01:00:00

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
VENV="${MATTERGEN_VENV:-${SCRATCH:?set SCRATCH}/mattergen-venvs/mattergen}"
EXPERIMENT="${EXPERIMENT:?set EXPERIMENT}"
TRIAL="${TRIAL:-1}"
LOCAL_BATCH="${LOCAL_BATCH:?set LOCAL_BATCH}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
MEASURED_STEPS="${MEASURED_STEPS:-100}"
SEED="${SEED:-20261229}"
LOSS_REDUCE="${LOSS_REDUCE:-sum}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt}"
[[ -d "${REPO_ROOT}/datasets/OMat24-v2.bp" ]] || { echo "missing OMat24-v2.bp" >&2; exit 1; }
[[ -s "${CHECKPOINT_PATH}" ]] || { echo "missing checkpoint ${CHECKPOINT_PATH}" >&2; exit 1; }
OUT="${OUT:-${REPO_ROOT}/numerical_results/${EXPERIMENT}/perlmutter/nodes-${SLURM_JOB_NUM_NODES}/trial-${TRIAL}/job-${SLURM_JOB_ID}}"
NNODES="${SLURM_JOB_NUM_NODES}"
NTASKS=$((NNODES * 4))
mkdir -p "${OUT}/raw" "${OUT}/telemetry"
export OUTPUT_DIR="${OUT}/raw" MATTERGEN_BENCHMARK_DIR="${OUT}/telemetry"
export MATTERGEN_BENCHMARK_WARMUP_STEPS="${WARMUP_STEPS}"
export PYTHONPATH="${REPO_ROOT}" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 TMPDIR=/tmp
source "${REPO_ROOT}/installation_scripts/module-to-load-perlmutter.sh"
source "${VENV}/bin/activate"
export MATTERGEN_BACKEND=nccl NCCL_DEBUG=WARN OMP_NUM_THREADS=16
if [[ "${EXPERIMENT}" == "S2" ]]; then
    export MATTERGEN_DETERMINISTIC_CORRUPTION=1 MATTERGEN_CORRUPTION_SEED="${SEED}"
fi
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)"
export MASTER_PORT="${MASTER_PORT:-29500}"
SOURCE_FINGERPRINT_OUT="${OUT}/source_fingerprint.json" \
  python "${REPO_ROOT}/numerical_results/shared/scripts/source_fingerprint.py"
cat > "${OUT}/job_manifest.json" <<EOF
{
  "experiment": "${EXPERIMENT}", "platform": "perlmutter", "job_id": "${SLURM_JOB_ID}",
  "git_commit": "$(git -C "${REPO_ROOT}" rev-parse HEAD)", "nodes": ${NNODES},
  "ranks_per_node": 4, "ranks": ${NTASKS},
  "physical_accelerator_packages": $((NNODES * 4)),
  "logical_accelerator_devices": $((NNODES * 4)), "local_batch_size": ${LOCAL_BATCH},
  "global_batch_size": $((NTASKS * LOCAL_BATCH)), "warmup_steps": ${WARMUP_STEPS},
  "measured_steps": ${MEASURED_STEPS}, "seed": ${SEED}, "trial": ${TRIAL},
  "loss_reduce": "${LOSS_REDUCE}", "checkpoint": "${CHECKPOINT_PATH}",
  "checkpoint_load_mode": "weights_only", "dataset": "${REPO_ROOT}/datasets/OMat24-v2.bp",
  "data_cache_condition": "not forced; shared-filesystem cold/warm state not controlled"
}
EOF
srun --ntasks="${NTASKS}" --ntasks-per-node=4 --cpus-per-task=16 --gpus-per-task=1 \
  mattergen-train \
    data_module=OMat24-v2 \
    ++checkpoint_path="${CHECKPOINT_PATH}" \
    native_trainer.checkpoint_load_mode=weights_only \
    native_trainer.max_train_steps=$((WARMUP_STEPS + MEASURED_STEPS)) \
    native_trainer.step_timing_every_n_steps=0 \
    data_module.batch_size.train=${LOCAL_BATCH} \
    data_module.batch_size.val=${LOCAL_BATCH} \
    model_module.diffusion_module.loss_fn.reduce="${LOSS_REDUCE}" \
    trainer.max_epochs=1 \
    trainer.check_val_every_n_epoch=999 \
    trainer.checkpoint.every_n_train_steps=0 \
    trainer.checkpoint.every_n_epochs=0 \
    seed=${SEED} \
    ~trainer.logger ${EXTRA_OVERRIDES:-}
