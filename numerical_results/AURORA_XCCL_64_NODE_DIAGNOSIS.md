# Aurora XCCL 64-node diagnosis

## Status

ChemForceGen native DDP ran through 32 Aurora nodes with the original campaign configuration. At 64 nodes (768 ranks), diagnostics exposed backward collective hangs and an XCCL process-group teardown race. The teardown race is fixed. The static-graph configuration first proposed for the backward hang is **withdrawn**: it completed one optimizer step but stalls before step 2, including on a single node (see Correction). The current candidate is `native_trainer.gradient_sync=post_backward`, which replaces DDP bucket hooks with one flattened gradient all-reduce after backward. Job 9291024 validated it at 64 nodes: 768/768 ranks completed all 120 steps (20 warmup, 100 measured), PBS exit 0, and no oneCCL errors.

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

Static graph is not a valid production setting for ChemForceGen; defaults remain `find_unused_parameters: true` and `static_graph: false`. The custom non-finite-gradient DDP communication hook is disabled by default (`log_nonfinite_local_gradients: false`). The controlled S3 `gradient_nan` detection remains available because it checks gradients after backward and coordinates a global termination flag.

## Correction: static graph stalls on step 2

The one-step validations above did not exercise a second DDP iteration. Two longer runs did:

- Job 9290587 (64 nodes, static graph, 120 planned steps): all 768 ranks recorded step 1, then no rank reached step 2 in 47 minutes. Canceled, exit 143.
- Job 9290820 (1 node, 12 ranks, static graph, 5 planned steps): step 1 completed at 20:16:14 and no further step was recorded. Canceled, exit 143.

The single-node stall shows the static-graph failure is not an Aurora-scale effect: DDP static-graph mode requires an identical parameter-participation pattern every iteration, which ChemForceGen does not guarantee. The first static-graph iteration succeeds because DDP delays all-reductions until the end of that iteration.

## Candidate fix: post-backward gradient synchronization

`native_trainer.gradient_sync=post_backward` wraps the model in `PostBackwardGradientSync` instead of DDP:

- Parameters and buffers are broadcast from rank 0 once at wrap time.
- After `loss.backward()`, all gradients (zeros for parameters without a gradient) are flattened into one tensor, all-reduced with `SUM`, and divided by the world size, which is the same average DDP computes.
- No reducer, bucket hooks, unused-parameter scan, or autograd-thread collectives are involved, so varying parameter participation cannot desynchronize ranks.

The cost is that gradient communication no longer overlaps backward compute. Scaling results are comparable only across runs that use the same `gradient_sync` mode.

Unit validation: `test_post_backward_sync_averages_and_handles_unused_parameters` (2 Gloo ranks, one rank leaving a layer unused) matches the analytic averaged gradients.

## Validation record

- Unit validation: `mattergen/diffusion/tests/test_rank_local_sum_ddp.py` and `mattergen/common/tests/test_fault_injection.py`: 7 passed.
- Backward completion before the teardown fix: job 9285547, 768/768 optimizer-step telemetry events, exit 143 during XCCL teardown.
- Clean exit after the teardown fix: job 9287562, PBS exit 0 after 215 seconds, 768/768 optimizer-step events, 768/768 `after_native_fit` traces, and zero `CCL_ERROR`/`comm_impl is null` messages. This was a one-step run and does not validate static graph.
- Static graph repeated-step failure: jobs 9290587 (64 nodes) and 9290820 (1 node).
- Post-backward sync, 1 node: job 9290844, 5/5 steps, PBS exit 0.
- Post-backward sync, 64 nodes: job 9291024, 768/768 ranks completed 120/120 steps, PBS exit 0, no oneCCL errors, median step 1.171 s, 3.95e5 atoms/s. An earlier attempt (job 9290840) failed at rendezvous with `EADDRINUSE` on a job-ID-derived `MASTER_PORT`; the job script now selects a free port on the head node.
- Publication criterion: a 64-node run must complete the intended warmup and measurement steps with PBS exit 0, 768 optimizer-step traces, and no oneCCL error. One successful optimizer step alone is diagnostic evidence, not a scaling measurement.

## Reproduction

The diagnostic uses the production scheduler, GemNetT, native trainer, corrected-v1 checkpoint, and OMat24 ADIOS2 data:

```bash
OUT="$PWD/numerical_results/S1/aurora/diagnostics/64-node-post-backward"
mkdir -p "$OUT"
qsub -N cfg-s1-64-pbsync -q debug-scaling -l select=64 -l walltime=01:00:00 \
  -o numerical_results/S1/aurora/logs \
  -v REPO_ROOT=$PWD,EXPERIMENT=S1,TRIAL=diag-post-backward,LOCAL_BATCH=32,\
WARMUP_STEPS=20,MEASURED_STEPS=100,LOSS_REDUCE=sum,NUM_WORKERS=8,SEED=20261229,\
OUT=$OUT,MATTERGEN_RANK_TRACE_FILE=$OUT/rank-trace.log,\
EXTRA_OVERRIDES=native_trainer.gradient_sync=post_backward \
  numerical_results/shared/jobs/aurora_benchmark.pbs
```

Summarize the per-rank final stages with:

```bash
python numerical_results/shared/scripts/summarize_rank_trace.py \
  "$OUT/rank-trace.log"
```
