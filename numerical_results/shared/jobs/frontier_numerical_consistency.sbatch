#!/bin/bash
#SBATCH -A LRN110
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH -t 00:45:00
#SBATCH -C nvme

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
SEED="${SEED:-20261229}"
OUT="${OUT:-${REPO_ROOT}/numerical_results/shared/numerical_consistency/frontier/job-${SLURM_JOB_ID}}"
mkdir -p "${OUT}/raw" "${OUT}/telemetry"
export REPO_ROOT OUTPUT_DIR="${OUT}/raw" MATTERGEN_BENCHMARK_DIR="${OUT}/telemetry"
export MATTERGEN_NUMERICAL_DIAGNOSTICS=1 MATTERGEN_BENCHMARK_WARMUP_STEPS=0
export MATTERGEN_DETERMINISTIC_CORRUPTION=1 MATTERGEN_CORRUPTION_SEED="${SEED}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt}"
export TRAIN_OVERRIDES="native_trainer.checkpoint_load_mode=weights_only native_trainer.max_train_steps=1 native_trainer.step_timing_every_n_steps=0 data_module.batch_size.train=8 data_module.batch_size.val=8 data_module.num_workers.train=0 model_module.diffusion_module.loss_fn.reduce=sum trainer.max_epochs=1 trainer.check_val_every_n_epoch=999 trainer.checkpoint.every_n_train_steps=0 trainer.checkpoint.every_n_epochs=0 seed=${SEED}"
cat > "${OUT}/manifest.json" <<EOF
{"platform":"frontier","job_id":"${SLURM_JOB_ID}","git_commit":"$(git -C "${REPO_ROOT}" rev-parse HEAD)","seed":${SEED},"ranks":1,"nodes":1,"local_batch_size":8,"global_batch_size":8,"warmup_steps":0,"measured_steps":1,"precision":"float32","loss_reduce":"sum","checkpoint":"${CHECKPOINT_PATH}"}
EOF
exec bash "${REPO_ROOT}/job-frontier-mattergen-train-rocm711.sh"
