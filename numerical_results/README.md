# ChemForceGen S1-S3 computational experiments

These experiments reuse the production ChemForceGen native PyTorch DDP trainer, GemNetT diffusion model, OMat24 ADIOS2 dataset, pinned corrected-v1 checkpoint and production loss. No synthetic model or kernel is used for performance measurements.

## Scope

- S1: weak scaling, constant local batch of 32 structures per rank.
- S2: strong scaling, fixed 384-structure Aurora workload, exact sample-ID equality across 1-32 nodes, `per_atom_mean` loss normalization.
- S3: ADIOS retry, persistent read failure, non-finite gradients, parameter inconsistency, stragglers, checkpoint restart and bounded scheduler chaining.

Aurora is verified from job 9283647: 12 ranks, 12 distinct XPU tile masks, XCCL, ADIOS2 2.10.2 and checkpoint read/write. Frontier and Perlmutter scripts are prepared but unexecuted because SSH access is unavailable from this Aurora login node.

The 64-node Aurora backward and XCCL teardown investigation is recorded in [AURORA_XCCL_64_NODE_DIAGNOSIS.md](AURORA_XCCL_64_NODE_DIAGNOSIS.md), including controlled A/B runs, observed rank behavior, the mitigation, and the publication criterion for a completed scaling point.

## Aurora setup

```bash
source installation_scripts/module-to-load-aurora.sh
source /lus/flare/projects/HydraGNN/mlupopa/MatterGen-Installation-Aurora/mattergen_venv/bin/activate
```

## Tests

```bash
python -m pytest \
  mattergen/common/tests/test_adios_read_retry.py \
  mattergen/common/tests/test_fault_injection.py \
  mattergen/common/tests/test_node_budget_sampler.py \
  mattergen/diffusion/tests/test_losses.py \
  numerical_results/shared/tests
```

## Smokes and environment validation

```bash
qsub -v REPO_ROOT=$PWD numerical_results/shared/jobs/aurora_validate_environment.pbs
python numerical_results/shared/scripts/submit_aurora_scaling.py S1 --max-nodes 2 --smoke
python numerical_results/shared/scripts/submit_aurora_scaling.py S1 --max-nodes 2 --smoke --max-submit 1
python numerical_results/shared/scripts/submit_aurora_scaling.py S2 --max-nodes 2 --smoke
qsub -v REPO_ROOT=$PWD numerical_results/shared/jobs/aurora_numerical_consistency.pbs
```

The last `--smoke` commands are short 2-warmup/3-measurement runs. Production collection excludes them with `--min-measured-steps 100`.

## Aurora S1/S2

```bash
python numerical_results/shared/scripts/submit_aurora_scaling.py S1 --max-nodes 1024 --repetitions 3
python numerical_results/shared/scripts/submit_aurora_scaling.py S2 --max-nodes 32 --repetitions 3
```

Submission is resumable and defaults to five new jobs per invocation. Re-run it as scheduler slots clear. S1 has three repetitions through 128 nodes and one measurement at 256, 512 and 1,024 nodes. The S2 sequence stops at 32 nodes because the fixed 384-structure workload would require empty ranks beyond that point.

Do not use `static_graph=true`; it stalls after the first optimizer step even on one node. Aurora runs at 64 nodes and above are being validated with `native_trainer.gradient_sync=post_backward`. See [AURORA_XCCL_64_NODE_DIAGNOSIS.md](AURORA_XCCL_64_NODE_DIAGNOSIS.md) before treating a diagnostic step as a publication measurement.

## Aurora S3

```bash
python numerical_results/shared/scripts/submit_aurora_faults.py --nodes 1 --repetitions 1 --scenarios reference
python numerical_results/shared/scripts/submit_aurora_faults.py --nodes 1 --repetitions 1 --scenarios adios-a1
python numerical_results/shared/scripts/submit_aurora_checkpoint_recovery.py --trial 1
python numerical_results/shared/scripts/submit_aurora_job_chain.py --trial 1
```

Repeat with each planned scenario. Persistent ADIOS failure and gradient-NaN jobs are expected to terminate nonzero; that is the tested coherent-failure outcome, not a scheduler error.

## Postprocessing

```bash
python numerical_results/shared/scripts/collect_scaling.py --root numerical_results --out numerical_results/shared/metrics
python numerical_results/shared/scripts/plot_scaling.py \
  --metrics numerical_results/shared/metrics/scaling_metrics.csv \
  --data-root numerical_results --root numerical_results
python numerical_results/S3/scripts/analyze_faults.py
python numerical_results/S3/scripts/analyze_checkpoint_recovery.py \
  --root numerical_results/S3/aurora/checkpoint-recovery/trial-1 \
  --out numerical_results/S3/metrics/checkpoint-recovery/trial-1
```

## Frontier and Perlmutter

Frontier uses the existing ROCm 7.1.1 packed environment and `job-frontier-mattergen-train-rocm711.sh`. First run `frontier_validate_environment.sbatch`, then submit `frontier_benchmark.sbatch` with the same `EXPERIMENT`, `LOCAL_BATCH`, `WARMUP_STEPS`, `MEASURED_STEPS`, `SEED` and `LOSS_REDUCE` variables.

On Perlmutter, set the site-specific module overrides and create the venv:

```bash
export NERSC_PYTORCH_MODULE=<verified module name>
export NERSC_CUDATOOLKIT_MODULE=<verified module name>
export NERSC_ADIOS2_MODULE=<verified module name or unset>
export SCRATCH=<NERSC scratch>
installation_scripts/setup_mattergen_env_perlmutter.sh
```

Submit the Perlmutter jobs with a valid account using `sbatch -A <account>`. The scripts do not claim a verified module version or account that cannot be checked from Aurora.

## Limitations recorded by design

- Frontier and Perlmutter performance is unmeasured here until you run the supplied jobs there.
- Streaming/checkpoint state: production checkpoints do not store RNG or sampler cursor state. Fixed `DistributedSampler` replay is tested, but exact stochastic continuation through restart is not claimed.
- S2 uses `per_atom_mean` normalization so the fixed global workload has the same effective normalization at each rank count; this is a separate measured protocol from the production S1 `sum` reduction.
- No extreme-scale, portability, automatic recovery or exact-replay claim is made without a completed run.
