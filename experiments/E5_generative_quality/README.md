# E5 — Generative quality and structural diversity

E5 analyzes C1, corrected C2/C3 and C4 without generating new evaluation data beyond the deterministic C1 restore and C4 campaign. Structures are original, unrelaxed geometries.

## Reproduce

```bash
qsub experiments/E5_generative_quality/jobs/e5_analysis.pbs
```

The job reads `configs/e5_config.json`, sample manifests and structure files in-place. It writes persistent descriptors, fingerprints and analysis artifacts under `metrics/`, figures/tables and a report.

## Descriptor

The primary descriptor contains:

- a 32-bin, 6 Å periodic radial-distance histogram;
- lattice lengths and angles;
- elemental composition fractions;
- volume per atom;
- coordination statistics.

It is invariant to translation, atom permutation and rigid rotation/translation by construction.

## Matching and novelty

All reported matching is exhaustive Pymatgen `StructureMatcher` comparison (periodic translations, equivalent representations and atom permutations) within compatible chemical-system/formula/atom-count groups; descriptors are not used to shortlist candidates. Uniqueness and the cross-campaign census use the default tolerance; novelty is reported at all three tolerance sets.

A separate recall experiment (`novelty_recall.csv`) tested a descriptor shortlist (at most 20 candidates within a standardized radius) against exhaustive matching. Its recall was too low because `StructureMatcher(scale=True)` accepts equivalent strained/scaled cells that can be far apart in descriptor space, so the shortlist was discarded and is not used for any reported result.

C1 restored from the deterministic E1 seed plan is the common reference. This is a fair comparison of generative populations, not a relaxed Materials Project/Alexandria corpus. OMat24 training-corpus novelty is explicitly not claimed exhaustive; `configs/e5_config.json` records that limitation.

## Limitations

- Unrelaxed instantaneous configurations are not claims of stable new phases.
- C4 is unrestricted chemistry and is analyzed without interpreting C3/C4 force differences as isolated causal effects.
- Descriptors are used for diversity, PCA and distribution distances only; uniqueness, cross-campaign duplicates and novelty rely solely on exhaustive Pymatgen matching.
