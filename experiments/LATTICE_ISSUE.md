# Known issue: distorted crystals in the ChemForceGen training data

**Affected:** every ChemForceGen result in E1, E2 and E3 (all checkpoints: epochs 47, 71 and 94).
**Not affected:** the MatterGen results, and the MLIP and DFT forces of the generated structures.

## What happened

`HydraGNNAdiosCrystalDataset` in `mattergen/common/data/adiosDataset.py` computed fractional coordinates correctly but returned the
lattice transposed. MatterGen stores lattice vectors as rows, so cells that are not symmetric enough reached the model with the wrong
lengths and angles. The volume, composition and force labels were correct: the model was trained to pair correct forces with the wrong structures.

The transpose was added in commit `f9f70ae` (2026-09-25), five days before training started (2026-09-30). The training logs do not record
the code version, so that the training run used this exact code is very likely but not proven.

## Evidence

400 random OMat24 training structures of at most 20 atoms, with forces from MACE (`small-omat-0`, trained on OMat24) compared with the
stored DFT forces. Three structures with a DFT force below 0.05 eV/Å are left out.

| Structure | n | within 2× of the DFT force | typical error |
|---|---|---|---|
| as stored in OMat24 | 397 | 98% | 1.02× |
| as given to the model | 397 | 66% | 1.22× |
| as given to the model, cells distorted by more than 1% | 253 | 49% | 2.09× |
| with the corrected loader | 397 | 98% | 1.02× |

Script: `E3_force_validation/scripts/lattice_loader_check.py`. Data: `E3_force_validation/analysis/lattice_loader_check.csv`.

## Consequences

- The results describe this checkpoint correctly, but they should not be read as the limits of the method.
- The distorted data probably contributes to the overlapping atoms and to the force overshoot. How much is unknown: the generated
  structures (30% within 2× for the in-distribution E3 targets) are further off than the distorted training data (66%).
- Existing checkpoints cannot be corrected afterwards. The model has to be retrained with the corrected loader
  (branch `fix/adios-lattice-transpose`), and E1 to E3 repeated.
