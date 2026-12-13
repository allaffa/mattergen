# E1 — Chemical-system fidelity (ChemForceGen vs. MatterGen)

Self-contained experiment directory. Everything is driven by [configs/e1_config.yaml](configs/e1_config.yaml).

## Layout

| path | content |
|---|---|
| `configs/` | master config, deterministic sample plan (`sample_plan_E1.csv`), atom-count distributions, resolved plan config; `smoke/` holds the 5-sample smoke plan |
| `checkpoints/` | frozen checkpoint directories (config + `last.ckpt` link) for the two models; `mattergen_hf/` is the official checkpoint downloaded from Hugging Face (the repository copy is only a Git-LFS pointer) |
| `scripts/` | `e1lib/` (chemistry, plan, storage, metrics, analysis), `scan_omat24.py`, `make_plan.py`, `run_generation.py`, `memtest.py`, `analyze.py`, `plot_figures.py`, `verify_outputs.py`, `make_report.py`, `status.py`, `env.sh` |
| `tests/` | pytest suite (28 tests; log of the pre-production run in `logs/pytest_pre_production.log`) |
| `jobs/` | Slurm scripts (`e1_generate.sbatch`, `e1_memtest.sbatch`) |
| `dataset_statistics/` | cached OMat24 statistics for the eight systems |
| `results/<campaign>/<system>/` | `batches/batch_XXXX/{structures.extxyz,raw.npz,manifest.jsonl,batch_meta.json,DONE}`, `attempts.jsonl`; `results/<campaign>/_provenance/` |
| `results_smoke/` | 80-configuration smoke test (never mixed with production) |
| `analysis/`, `tables/`, `figures/`, `reports/` | aggregated manifests, diagnostics, CSV/LaTeX tables, PDF/PNG figures, final report |

Campaigns: `C1b_mattergen_nomask`, `C2b_chemforcegen_nomask` (primary, tag `primary`; no hard element mask, learned conditioning only) and
`C1_mattergen`, `C2_chemforcegen` (supplementary, tag `masked`; repository inference path incl. element mask).

## Environment

```bash
source scripts/env.sh     # Frontier ROCm 7.1.1 modules + /lustre/orion/lrn110/proj-shared/$USER/envs/mattergen-rocm711
```
pytest is installed in a private directory (`.pydeps/`, added to `PYTHONPATH` by `env.sh`), not in the shared environment.

## Reproduce

```bash
source scripts/env.sh
python scripts/scan_omat24.py --data ../../datasets/OMat24-v2.bp --out-dir dataset_statistics --workers 8   # ~20 s
python scripts/dataset_report.py
python scripts/make_plan.py                                  # configs/sample_plan_E1.csv (4000 planned samples per campaign pair)
python -m pytest tests -v                                    # must pass before production
sbatch -N 1 jobs/e1_memtest.sbatch                           # memory-capacity test
for i in 1..8; do CAMPAIGNS=C1_mattergen,C2_chemforcegen sbatch -N 1 -t 01:30:00 jobs/e1_generate.sbatch; done   # independent 8-GCD workers
CAMPAIGNS=C1b_mattergen_nomask,C2b_chemforcegen_nomask sbatch -N 1 -t 01:30:00 jobs/e1_generate.sbatch
python scripts/status.py
python scripts/analyze.py --tag primary
python scripts/analyze.py --tag masked --campaign-a C1_mattergen --campaign-b C2_chemforcegen
python scripts/plot_figures.py --tag primary ; python scripts/plot_figures.py --tag masked --campaign-a C1_mattergen --campaign-b C2_chemforcegen
python scripts/verify_outputs.py --manifest analysis/sample_manifest_primary.csv --out analysis/roundtrip_primary.json
python scripts/make_report.py
```

## Design (what guarantees the requested properties)

* **Independent workers, no GPU communication.** Each `srun` task owns one GCD and pulls `(campaign, system, batch)` work units from a shared queue (`claims/*.claim`, atomic `O_EXCL` creation, heartbeat, stale takeover after 30 min).
* **Deterministic ids and seeds.** `sample_id = E1-<campaign>-<system>-<index>`; sample seed and batch seed are SeedSequence hashes of `(base_seed, system, index|batch)`; identical for matched campaigns. The torch RNG is seeded with the batch seed before each batch (batch composition is fixed by the plan).
* **Restart / duplicate prevention.** A batch is written into a temporary directory and published by one atomic `rename`; a `DONE` marker plus `manifest.jsonl` define completeness; existing batches are never overwritten; `analyze.py` audits missing / duplicate / unexpected ids against the plan.
* **Failures.** Software failures retry with the same seed (≤3 attempts, every attempt in `attempts.jsonl`); persistent failures commit per-sample `failed` rows. Chemically wrong structures are **never** regenerated.
* **Force conditioning disabled via the mask mechanism.** `force_rms` is omitted from the conditioning batch, so `PropertyEmbedding` selects the learned unconditional embedding (`_USE_UNCONDITIONAL_EMBEDDING`). The per-campaign audit asserts this (and that the `chemical_system` embedding differs from the unconditional one).
* **Original geometries preserved.** `structures.extxyz` (repository-native conversion of the generated lengths/angles/fractional coordinates) and `raw.npz` (lossless generated lattice matrix, fractional coordinates, atomic numbers). Nothing is relaxed, wrapped or perturbed.
