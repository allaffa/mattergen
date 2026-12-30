#!/bin/bash
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:45:00

set -euo pipefail
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
VENV="${MATTERGEN_VENV:-${SCRATCH:?set SCRATCH}/mattergen-venvs/mattergen}"
SEED="${SEED:-20261229}"
OUT="${OUT:-${REPO_ROOT}/numerical_results/shared/numerical_consistency/perlmutter/job-${SLURM_JOB_ID}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/experiments/E1_chemical_fidelity/checkpoints/chemforcegen_corrected_v1/checkpoints/last.ckpt}"
[[ -d "${REPO_ROOT}/datasets/OMat24-v2.bp" ]] || { echo "missing OMat24-v2.bp" >&2; exit 1; }
[[ -s "${CHECKPOINT_PATH}" ]] || { echo "missing checkpoint ${CHECKPOINT_PATH}" >&2; exit 1; }
mkdir -p "${OUT}/raw" "${OUT}/telemetry"
source "${REPO_ROOT}/installation_scripts/module-to-load-perlmutter.sh"
source "${VENV}/bin/activate"
export OUTPUT_DIR="${OUT}/raw" MATTERGEN_BENCHMARK_DIR="${OUT}/telemetry"
export MATTERGEN_NUMERICAL_DIAGNOSTICS=1 MATTERGEN_BENCHMARK_WARMUP_STEPS=0
export MATTERGEN_DETERMINISTIC_CORRUPTION=1 MATTERGEN_CORRUPTION_SEED="${SEED}"
export PYTHONPATH="${REPO_ROOT}" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export MATTERGEN_BACKEND=nccl OMP_NUM_THREADS=16
export MASTER_ADDR="$(scontrol show hostnames "${SLURM_NODELIST}" | head -n 1)" MASTER_PORT="${MASTER_PORT:-29599}"
cat > "${OUT}/manifest.json" <<EOF
{"platform":"perlmutter","job_id":"${SLURM_JOB_ID}","git_commit":"$(git -C "${REPO_ROOT}" rev-parse HEAD)","seed":${SEED},"ranks":1,"nodes":1,"local_batch_size":8,"global_batch_size":8,"warmup_steps":0,"measured_steps":1,"precision":"float32","loss_reduce":"sum","checkpoint":"${CHECKPOINT_PATH}"}
EOF
srun --ntasks=1 --ntasks-per-node=1 --cpus-per-task=16 --gpus-per-task=1 \
  mattergen-train data_module=OMat24-v2 ++checkpoint_path="${CHECKPOINT_PATH}" \
  native_trainer.checkpoint_load_mode=weights_only native_trainer.max_train_steps=1 \
  data_module.batch_size.train=8 data_module.batch_size.val=8 data_module.num_workers.train=0 \
  model_module.diffusion_module.loss_fn.reduce=sum trainer.max_epochs=1 \
  trainer.check_val_every_n_epoch=999 trainer.checkpoint.every_n_train_steps=0 \
  trainer.checkpoint.every_n_epochs=0 seed=${SEED} ~trainer.logger
