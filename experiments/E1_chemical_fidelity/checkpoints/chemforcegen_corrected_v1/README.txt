ChemForceGen corrected v1

This is the candidate validated in the matched E3 run on 2026-12-25. It begins from the epoch-71 checkpoint trained with the transposed OMat24 lattice, continues for 3,488 optimizer steps at 5e-5, then 1,750 steps at 2.5e-5 with the corrected lattice loader. Global step: 51,750. The later XPU sync test checkpoint is intentionally not included.

Inputs:
- source: outputs/chain-5999486/checkpoints/last.ckpt (epoch 71, SHA256 7a0c3b70ed61732a19cf6b109075cf42410e5eb475f3fd739d36a1763ef0d73e)
- training code: 524a782 (corrected lattice loader and empty-cache fix)
- 30 Aurora nodes, 12 ranks/node; 12-hour data module settings, 1-hour correction jobs
- corrected loader: cell vectors are not transposed

Validation on 4,000 matched E3 seeds, median of MACE-OMAT-0 small/medium and UMA-S-1.2/1.2.1:
- bad overlaps (<0.6 covalent-radii sum): 19.6% -> 1.8%
- short contacts (<0.8): 54.9% -> 27.0%
- exact requested chemistry: 90.7% -> 90.6%
- force RMS within 2x: 30.7% -> 63.7%
- typical force error: 3.90x -> 1.63x
- >10x too high: 29.7% -> 4.1%

Use this exact model and SHA for all new E1-E3 generation. Do not replace it with outputs/omat24-corrective-sync2/checkpoints/last.ckpt until that checkpoint passes an independent evaluation.
