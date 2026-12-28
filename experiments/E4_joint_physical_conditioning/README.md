# E4 — Joint physical conditioning

E4 reuses corrected-v1 C2/C3 outputs and adds C4, where force conditioning is active and chemical-system conditioning is omitted from the conditioning batch.

## Reproduce

```bash
python scripts/make_c4_plan.py
qsub jobs/e4_c4_generate.pbs
qsub -W depend=afterok:<C4> -W ... # use jobs/e4_e5_prepare.pbs after C1 and C4 finish
```

`prepare_e45.py` validates 4,000 restored C1 and 2,500 C4 samples, submits 20-model MLIP validation, E4/E5 postprocessing and the final E5 structural job. It is restartable because generation and MLIP outputs are skipped when complete.

## Inputs reused

- C2/C3: corrected-v1 generation manifests, structures and 20-MLIP predictions.
- C3 DFT: `corrected_v1/analysis/dft`.
- C1: deterministic E1 regeneration with the original MatterGen checkpoint.
- Checkpoint: `chemforcegen_corrected_v1`, SHA `a27572ea950d32a854743bf1261ca2bd29fe333aec8b3647235161f9866068e2`.

## Statistics

- Requested configurations are the denominator for generation/structural/chemical/joint success.
- Chemical differences use paired-seed bootstrap C2/C3 comparisons because the generation plan and seeds are matched.
- C3/C4 aggregate comparison is descriptive; C4 composition is unrestricted and is not a controlled chemistry-matched ablation.
- Wilson intervals are used for binomial rates, and bootstrap intervals for differences.
- 0.01 eV/Å remains explicitly out of distribution.

## Outputs

- `metrics/chemical_effect.csv`
- `metrics/c3_force_control.csv`, `c4_force_control.csv`
- `metrics/joint_success_curves.csv`
- `metrics/dft_joint_success_curves.csv`
- `tables/e4_consolidated.{csv,tex}`
- `figures/E4_*.{png,pdf}`
- `reports/E4_report.md`
