# Aurora XCCL 64-node diagnosis

## Status

ChemForceGen native DDP ran through 32 Aurora nodes with the original campaign configuration. At 64 nodes (768 ranks), repeated one-step diagnostics exposed two distinct scale-dependent problems: backward collective hangs and an XCCL process-group teardown race. The backward configuration and XCCL shutdown code were changed after controlled diagnostics. Job 9287562 validated the fix with PBS exit 0, 768/768 optimizer-step events, 768/768 `after_native_fit` traces, and no oneCCL error. This one-step validation establishes clean backward and shutdown behavior; it is not a completed 100-step S1 scaling measurement.

## Symptoms

The original 64-node production trial, PBS job 9284249, initialized all 768 ranks, constructed the ADIOS2 dataset, wrapped DDP, loaded checkpoint weights, and entered the training loop. It did not record an optimizer step before the one-hour allocation expired.

Two later one-step runs with `NUM_WORKERS=0` isolated the failure from DataLoader worker fan-out:

- Job 9284971: 767 ranks reached `after_first_optimizer_step`; rank 380 stopped at `before_first_backward`.
- Job 9285082: 766 ranks reached `after_first_optimizer_step`; ranks 259 and 308 stopped at `before_first_backward`.

The stalled ranks moved between hosts and XPU tiles across retries. This is evidence against a persistent host, tile, or ADIOS reader failure.

## Controlled tests

### 1. Remove DataLoader worker fan-out

Disabling workers removed 6,144 concurrent DataLoader subprocesses as a variable. All ranks loaded a first batch and entered forward, but first-step backward still hung. Therefore, DataLoader startup was not the controlling failure.

### 2. Disable the custom DDP communication hook

Job 9285422 disabled `native_trainer.log_nonfinite_local_gradients`. This removed the custom communication hook while retaining the separate coordinated post-backward non-finite-gradient check used by S3.

Result: 766 ranks completed the optimizer step, but ranks 271 and 487 still stopped before backward. The custom hook was therefore not the sole cause.

### 3. Static graph and no unused-parameter scan

Job 9285547 used the following backward configuration:

```text
native_trainer.log_nonfinite_local_gradients=false
native_trainer.find_unused_parameters=false
native_trainer.static_graph=true
```

All 768 ranks wrote an `optimizer_step` telemetry event. This is the direct evidence that the backward collective completed with the static-graph/no-unused-parameter configuration.

## Root-cause assessment

The evidence supports a scale-dependent interaction between XCCL, DDP's dynamic graph/unused-parameter coordination, and the production ChemForceGen graph. The original configuration used:

```yaml
find_unused_parameters: true
static_graph: false
```

At 768 ranks, this repeatedly left a small number of otherwise healthy ranks unable to finish backward. The exact internal PyTorch/oneCCL failure mode is not visible from the Python trace, so this repository does not claim a narrower upstream-library root cause than the evidence supports.

The custom non-finite-gradient DDP communication hook was also removed from production defaults because it wrapped every backward bucket all-reduce. Its removal alone did not fix the hang, but retaining only the native PyTorch DDP hook reduces collective complexity.

## Teardown race

Although job 9285547 completed all 768 optimizer steps, it exited 143. The log showed:

```text
oneCCL: comm.hpp:1078 get_atl_comm: EXCEPTION: comm_impl is null
```

724 ranks had already reached `after_native_fit` while 44 remained at the end-of-step trace. The XCCL communicator was being destroyed by early-exiting ranks while other ranks were still completing redundant final barriers or communicator operations.

The XCCL-specific cleanup mitigation is:

- Do not run the final training barrier on XCCL.
- Do not explicitly destroy the process group on XCCL during normal one-shot process exit.
- Preserve final barrier and `destroy_process_group()` behavior for NCCL and Gloo.

The process lifecycle owns the final XCCL communicator cleanup. This avoids a Python-level destroy race in which an active collective observes an already-null oneCCL communicator.

## Production configuration

For Aurora extreme-scale S1 runs, use:

```yaml
native_trainer.log_nonfinite_local_gradients: false
native_trainer.find_unused_parameters: false
native_trainer.static_graph: true
```

`log_nonfinite_local_gradients` is now false by default. The controlled S3 `gradient_nan` detection remains available because it checks gradients after backward and coordinates a global termination flag; it does not depend on the removed DDP communication hook.

Static graph is justified only for the production graph path used here. Do not reuse it for a model whose set of parameters participating in backward changes between iterations.

## Validation record

- Unit validation: `mattergen/diffusion/tests/test_rank_local_sum_ddp.py` and `mattergen/common/tests/test_fault_injection.py`: 7 passed.
- Backward completion before the teardown fix: job 9285547, 768/768 optimizer-step telemetry events, exit 143 during XCCL teardown.
- Clean exit after the teardown fix: job 9287562, PBS exit 0 after 215 seconds, 768/768 optimizer-step events, 768/768 `after_native_fit` traces, and zero `CCL_ERROR`/`comm_impl is null` messages.
- Publication criterion: a 64-node run must complete the intended warmup and measurement steps with PBS exit 0, 768 optimizer-step traces, and no oneCCL error. One successful optimizer step alone is diagnostic evidence, not a scaling measurement.

## Reproduction

The diagnostic uses the production scheduler, GemNetT, native DDP trainer, corrected-v1 checkpoint, and OMat24 ADIOS2 data:

```bash
OUT="$PWD/numerical_results/S1/aurora/diagnostics/64-node-shutdown-fixed"
mkdir -p "$OUT"
qsub -N cfg-s1-64-fixed -q debug-scaling -l select=64 -l walltime=01:00:00 \
  -o numerical_results/S1/aurora/logs \
  -v REPO_ROOT=$PWD,EXPERIMENT=S1,TRIAL=diag-shutdown-fixed,LOCAL_BATCH=32,\
WARMUP_STEPS=0,MEASURED_STEPS=1,LOSS_REDUCE=sum,NUM_WORKERS=0,SEED=20261229,\
OUT=$OUT,MATTERGEN_RANK_TRACE_FILE=$OUT/rank-trace.log,\
EXTRA_OVERRIDES='native_trainer.log_nonfinite_local_gradients=false native_trainer.find_unused_parameters=false native_trainer.static_graph=true' \
  numerical_results/shared/jobs/aurora_benchmark.pbs
```

Summarize the per-rank final stages with:

```bash
python numerical_results/shared/scripts/summarize_rank_trace.py \
  "$OUT/rank-trace.log"
```
