#!/bin/bash
#SBATCH -A LRN110
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=closest
#SBATCH -t 01:00:00
#SBATCH -C nvme

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
EXPERIMENT="${EXPERIMENT:?set EXPERIMENT}"
TRIAL="${TRIAL:-1}"
LOCAL_BATCH="${LOCAL_BATCH:?set LOCAL_BATCH}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
MEASURED_STEPS="${MEASURED_STEPS:-100}"
SEED="${SEED:-20261229}"
LOSS_REDUCE="${LOSS_REDUCE:-sum}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt}"
OUT="${OUT:-${REPO_ROOT}/numerical_results/${EXPERIMENT}/frontier/nodes-${SLURM_JOB_NUM_NODES}/trial-${TRIAL}/job-${SLURM_JOB_ID}}"
mkdir -p "${OUT}/raw" "${OUT}/telemetry"
export OUTPUT_DIR="${OUT}/raw"
export MATTERGEN_BENCHMARK_DIR="${OUT}/telemetry"
export MATTERGEN_BENCHMARK_WARMUP_STEPS="${WARMUP_STEPS}"
export REPO_ROOT CHECKPOINT_PATH
if [[ "${EXPERIMENT}" == "S2" ]]; then
    export MATTERGEN_DETERMINISTIC_CORRUPTION=1 MATTERGEN_CORRUPTION_SEED="${SEED}"
fi
export TRAIN_OVERRIDES="native_trainer.checkpoint_load_mode=weights_only native_trainer.max_train_steps=$((WARMUP_STEPS + MEASURED_STEPS)) data_module.batch_size.train=${LOCAL_BATCH} data_module.batch_size.val=${LOCAL_BATCH} model_module.diffusion_module.loss_fn.reduce=${LOSS_REDUCE} trainer.max_epochs=1 trainer.check_val_every_n_epoch=999 trainer.checkpoint.every_n_train_steps=0 trainer.checkpoint.every_n_epochs=0 seed=${SEED}"
SOURCE_FINGERPRINT_OUT="${OUT}/source_fingerprint.json" \
  python3 "${REPO_ROOT}/numerical_results/shared/scripts/source_fingerprint.py"
cat > "${OUT}/job_manifest.json" <<EOF
{
  "experiment": "${EXPERIMENT}", "platform": "frontier", "job_id": "${SLURM_JOB_ID}",
  "git_commit": "$(git -C "${REPO_ROOT}" rev-parse HEAD)", "nodes": ${SLURM_JOB_NUM_NODES},
  "ranks_per_node": 8, "ranks": ${SLURM_NTASKS},
  "physical_accelerator_packages": $((SLURM_JOB_NUM_NODES * 4)),
  "logical_accelerator_devices": $((SLURM_JOB_NUM_NODES * 8)), "local_batch_size": ${LOCAL_BATCH},
  "global_batch_size": $((SLURM_NTASKS * LOCAL_BATCH)), "warmup_steps": ${WARMUP_STEPS},
  "measured_steps": ${MEASURED_STEPS}, "seed": ${SEED}, "trial": ${TRIAL},
  "loss_reduce": "${LOSS_REDUCE}", "checkpoint": "${CHECKPOINT_PATH}",
  "checkpoint_load_mode": "weights_only", "dataset": "${REPO_ROOT}/datasets/OMat24-v2.bp",
  "data_cache_condition": "not forced; shared-filesystem cold/warm state not controlled"
}
EOF
exec bash "${REPO_ROOT}/job-frontier-mattergen-train-rocm711.sh"
