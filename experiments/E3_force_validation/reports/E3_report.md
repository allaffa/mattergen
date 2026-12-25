# E3 — Force-conditioned generation validation

_Generated from saved Aurora generation and MLIP evaluation artifacts; no values are entered by hand._

> **Warning: known training-data issue.** ChemForceGen was very likely trained on distorted crystals, because the data loader returned
> the lattice transposed for many OMat24 structures. Results for ChemForceGen describe this checkpoint and should not be read as the
> limits of the method. MatterGen results, and the MLIP and DFT forces of the generated structures, are not affected.
> Details: [LATTICE_ISSUE.md](../../LATTICE_ISSUE.md).

## 1. Generation integrity

- 4,000 generated structures per force target (500 per chemical system).
- Targets: 0.01, 0.10, 0.50, 1.00, and 2.00 eV/Å.
- The 0.01 target is reused from the E2 C3-low campaign.
- **The 0.01 eV/Å target is classified as an out-of-distribution (OOD) evaluation** (Section 2).
- Generation manifests contain no missing, duplicate, or unexpected E3 samples.
- Raw `.npz` and `.extxyz` round trips passed for all 16,000 newly generated E3 structures.

## 2. Distribution class of the force targets

**The 0.01 eV/Å target is an out-of-distribution evaluation**: 0.01 eV/Å is 4.3 standard deviations below the training mean of log10(force_rms), only 0.0032% of OMat24 training configurations have a force that low, and the eight E3 systems contribute 1 of those. Results at this target measure extrapolation and are reported separately from the in-distribution targets.

Rule: a target is OOD if it lies more than 3 standard deviations from the training mean of log10(force_rms) (the model's own scaler), or if fewer than 0.1% of the training configurations lie beyond it.

|   target_force_rms |   z_log10_force_rms |   train_fraction_at_or_below |   n_train_e3_systems_at_or_below | distribution_class   |
|-------------------:|--------------------:|-----------------------------:|---------------------------------:|:---------------------|
|               0.01 |            -4.2938  |                    3.191e-05 |                                1 | out-of-distribution  |
|               0.1  |            -2.2403  |                    0.027469  |                              401 | in-distribution      |
|               0.5  |            -0.80497 |                    0.16789   |                             2423 | in-distribution      |
|               1    |            -0.18681 |                    0.42569   |                             5248 | in-distribution      |
|               2    |             0.43135 |                    0.69266   |                             9393 | in-distribution      |

The class describes the force target only. Coverage also depends on chemistry: Nb-Ta-V-Hf-Zr-Ti is absent from OMat24, so its composition is out of distribution at every force target. OMat24 structures (train + validation) near each target, per system:

| system           |   n_structures |   n_le_0.01 |   n_0.08_0.125 |   n_0.4_0.625 |   n_0.8_1.25 |   n_1.6_2.5 |
|:-----------------|---------------:|------------:|---------------:|--------------:|-------------:|------------:|
| Li-Ti-O          |           3765 |           0 |             65 |           172 |         1115 |         549 |
| Cd-Zn-Te         |           2185 |           0 |            118 |           527 |          277 |          99 |
| Nb-Ta-V-Hf-Zr-Ti |              0 |           0 |              0 |             0 |            0 |           0 |
| Si-C             |           6044 |           0 |             31 |           166 |          572 |        1180 |
| Cs-Pb-I          |           1329 |           0 |             55 |           207 |          296 |         125 |
| Mg-H             |            907 |           0 |             11 |           164 |          145 |          61 |
| Ba-Ti-O          |           2181 |           0 |             21 |            91 |          268 |         506 |
| Bi-Te            |           1590 |           1 |             43 |           171 |          285 |         240 |

## 3. MLIP ensemble coverage

Evaluations: 320,000. Models: 20. Errors: 0.

## 4. Force control: log error (primary metric)

The primary metric is the log error |log10(measured/target)|. The tolerance scales with the target, and 2× too high counts the same as 2× too low. 0.301 dex is a factor of 2. For scale, the MLIP ensemble agrees with DFT to 0.10 dex RMS (1.26×) on 592 E2 structures. Section 8 checks the E3 targets directly.

|   target_force_rms | distribution_class   |   median_log_error |   log_error_ci_lo |   log_error_ci_hi |   typical_fold_error |   frac_within_2x |   frac_within_3x |   frac_below_target |
|-------------------:|:---------------------|-------------------:|------------------:|------------------:|---------------------:|-----------------:|-----------------:|--------------------:|
|              0.010 | out-of-distribution  |              1.838 |             1.822 |             1.859 |               68.840 |            0.004 |            0.013 |               0.002 |
|              0.100 | in-distribution      |              0.940 |             0.915 |             0.967 |                8.713 |            0.081 |            0.168 |               0.043 |
|              0.500 | in-distribution      |              0.443 |             0.424 |             0.470 |                2.776 |            0.378 |            0.519 |               0.075 |
|              1.000 | in-distribution      |              0.362 |             0.345 |             0.378 |                2.300 |            0.434 |            0.600 |               0.112 |
|              2.000 | in-distribution      |              0.570 |             0.546 |             0.599 |                3.719 |            0.322 |            0.448 |               0.126 |

`log_error_ci_*`: bootstrap 95% interval of the median. `typical_fold_error` = 10^median log error.

Over the in-distribution targets together, the median log error is 0.58 dex (3.8×) and 30% of structures are within 2× of their target. Without Nb-Ta-V-Hf-Zr-Ti, whose chemistry is absent from OMat24, these are 0.59 dex (3.9×) and 31%.

Structures within 2× of the target, per system (%):

| system           |   0.01 eV/Å |   0.1 eV/Å |   0.5 eV/Å |   1 eV/Å |   2 eV/Å |
|:-----------------|------------:|-----------:|-----------:|---------:|---------:|
| Li-Ti-O          |           0 |          5 |         22 |       43 |       15 |
| Cd-Zn-Te         |           1 |         13 |         44 |       48 |       41 |
| Nb-Ta-V-Hf-Zr-Ti |           0 |          0 |         26 |       35 |       42 |
| Si-C             |           0 |          0 |          3 |       19 |       19 |
| Cs-Pb-I          |           0 |          8 |         48 |       41 |       48 |
| Mg-H             |           1 |         24 |         79 |       73 |       23 |
| Ba-Ti-O          |           0 |          8 |         32 |       49 |       32 |
| Bi-Te            |           1 |          6 |         47 |       41 |       37 |

### Cross-target comparison

Percentage of structures within 2× of each target (columns), by what they were generated for (rows). If conditioning selected the requested force, each column would peak on its own target.

| source                           |   0.01 eV/Å |   0.1 eV/Å |   0.5 eV/Å |   1 eV/Å |   2 eV/Å |
|:---------------------------------|------------:|-----------:|-----------:|---------:|---------:|
| generated for 0.01               |         0.4 |       12.7 |       40.9 |     35.8 |     21.3 |
| generated for 0.1                |         0.4 |        8.1 |       40.1 |     34.6 |     25.5 |
| generated for 0.5                |         0.0 |        0.2 |       37.8 |     52.5 |     34.9 |
| generated for 1                  |         0.0 |        0.1 |       10.9 |     43.4 |     56.6 |
| generated for 2                  |         0.0 |        0.1 |        2.5 |     12.0 |     32.2 |
| ChemForceGen, no force condition |         0.0 |        0.2 |        6.0 |     17.0 |     25.5 |
| MatterGen (no force target)      |         3.6 |       42.9 |       28.9 |     10.2 |      1.6 |

Own target against the best other ChemForceGen target (same seeds, paired 95% interval):

| target    | distribution_class   |   own target (%) | best other source   |   best other (%) |   difference (points) |   ci_lo |   ci_hi |
|:----------|:---------------------|-----------------:|:--------------------|-----------------:|----------------------:|--------:|--------:|
| 0.01 eV/Å | out-of-distribution  |              0.4 | generated for 0.1   |              0.4 |                   0.0 |    -0.3 |     0.3 |
| 0.1 eV/Å  | in-distribution      |              8.1 | generated for 0.01  |             12.7 |                   4.6 |     3.4 |     5.9 |
| 0.5 eV/Å  | in-distribution      |             37.8 | generated for 0.01  |             40.9 |                   3.1 |     1.0 |     5.2 |
| 1 eV/Å    | in-distribution      |             43.4 | generated for 0.5   |             52.5 |                   9.1 |     7.1 |    11.1 |
| 2 eV/Å    | in-distribution      |             32.2 | generated for 1     |             56.6 |                  24.4 |    22.4 |    26.4 |

Fraction of seeds whose force increases when the target is raised:

|   target_low |   target_high |   frac_seeds_force_increases |
|-------------:|--------------:|-----------------------------:|
|        0.010 |         0.100 |                        0.574 |
|        0.100 |         0.500 |                        0.685 |
|        0.500 |         1.000 |                        0.675 |
|        1.000 |         2.000 |                        0.744 |
|        0.010 |         2.000 |                        0.889 |
|        0.100 |         2.000 |                        0.846 |

## 5. Force response (absolute values)

Pooled ensemble-median RMS-force response (all chemical outcomes):

|   target_force_rms | distribution_class   |    n |   median |   median_over_target |   p25 |    p75 |   frac_le_0.1 |   frac_le_0.5 |   frac_le_1.0 |
|-------------------:|:---------------------|-----:|---------:|---------------------:|------:|-------:|--------------:|--------------:|--------------:|
|              0.010 | out-of-distribution  | 4000 |    0.688 |               68.840 | 0.300 |  2.121 |         0.076 |         0.384 |         0.613 |
|              0.100 | in-distribution      | 4000 |    0.870 |                8.702 | 0.383 |  2.938 |         0.043 |         0.339 |         0.537 |
|              0.500 | in-distribution      | 4000 |    1.382 |                2.764 | 0.742 |  4.569 |         0.000 |         0.075 |         0.385 |
|              1.000 | in-distribution      | 4000 |    2.257 |                2.257 | 1.355 |  6.132 |         0.000 |         0.011 |         0.112 |
|              2.000 | in-distribution      | 4000 |    7.239 |                3.619 | 3.048 | 29.669 |         0.000 |         0.006 |         0.026 |

Comparisons involving 0.01 eV/Å include an OOD target. Adjacent-target comparisons (bootstrap 95% median-ratio confidence intervals):

| subset   | a                          | b                          |   target_a |   target_b |   median_a |   median_b |   median_ratio_b_over_a |   ratio_ci_lo |   ratio_ci_hi |     mwu_p |
|:---------|:---------------------------|:---------------------------|-----------:|-----------:|-----------:|-----------:|------------------------:|--------------:|--------------:|----------:|
| all      | C3low_chemforcegen_nomask  | C3f010_chemforcegen_nomask |       0.01 |        0.1 |      0.688 |       0.87 |                    1.26 |          1.18 |          1.36 | 2.89e-15  |
| all      | C3f010_chemforcegen_nomask | C3f050_chemforcegen_nomask |       0.1  |        0.5 |      0.87  |       1.38 |                    1.59 |          1.48 |          1.74 | 1.8e-80   |
| all      | C3f050_chemforcegen_nomask | C3f100_chemforcegen_nomask |       0.5  |        1   |      1.38  |       2.26 |                    1.63 |          1.51 |          1.73 | 3.88e-87  |
| all      | C3f100_chemforcegen_nomask | C3f200_chemforcegen_nomask |       1    |        2   |      2.26  |       7.24 |                    3.21 |          2.97 |          3.45 | 4.48e-244 |

## 6. Chemical-system fidelity

|   target_force_rms |   n_requested |   n_exact |   exact_rate |
|-------------------:|--------------:|----------:|-------------:|
|              0.100 |      4000.000 |  3624.000 |        0.906 |
|              0.500 |      4000.000 |  3638.000 |        0.909 |
|              1.000 |      4000.000 |  3633.000 |        0.908 |
|              2.000 |      4000.000 |  3571.000 |        0.893 |

## 7. Interpretation

**In-distribution targets: a real but coarse effect.** Raising the target from 0.1 to 2 eV/Å (20×) raises the pooled median force 8.3×, so conditioning acts in the right direction. Calibration is poor: the typical error is 2.3–8.7× depending on the target, best at 1 eV/Å, where 43% of structures are within 2×. The error is mostly overshoot: only 4–13% of structures fall below their target.

**The requested value is not selected.** For 4 of 4 in-distribution targets, structures generated for another target hit it significantly more often than its own structures do. This is consistent with the systematic overshoot, and means the target should be read as a coarse control and not as a requested force.

**The response differs between systems.** The median force does not rise at every in-distribution step for Li-Ti-O, Si-C.

**Out-of-distribution target (0.01 eV/Å).** The typical error is 69×. This point tests extrapolation below the training forces. It must not be used to judge calibration within the training distribution, nor pooled with the in-distribution targets in a headline number. Being OOD is a likely contributor to the miss, not a demonstrated cause: the in-distribution targets also overshoot.

Chemical-system fidelity remains approximately 91.0%–89.3% over the four newly generated targets. The main fidelity loss is concentrated in the six-element Nb-Ta-V-Hf-Zr-Ti system rather than broad failure across the other systems.

Force statistics cover all structures with MLIPs and a random subset with DFT (Section 8). No structure was relaxed. Reported force statistics preserve the generated geometries and should not be interpreted as equilibration or phase stability.

## 8. DFT check

VASP 6.6.1 single points on the unrelaxed structures: 25 per system and target, drawn at random among chemically exact, structurally valid samples. **The settings are those of OMat24, the data the model was trained on**, generated with the OMat24 authors' own input set (`OMat24StaticSet`): spin-polarised PBE, 520 eV, tetrahedron smearing (ISMEAR=-5), Gamma-centred grids with 64 k-points per Å⁻³. OMat24 adds a Hubbard U only to oxides and fluorides of Co, Cr, Fe, Mn, Mo, Ni, V and W, so none applies here, and it has no dispersion correction. The POTCARs are identical to the OMat24 release except Cs_sv (PBE.64 instead of PBE.54).

The 0.01 eV/Å structures are the DFT subset of E2, generated on Frontier and recomputed here with the same settings as the other targets. MLIP columns use the same structures as DFT, so both differ from the full-sample values in Section 4. Unconverged and failed calculations are excluded from the force statistics.

|   target_force_rms |   calculations |   converged |   DFT median force |   DFT median log error |   MLIP median log error |   DFT within 2x (%) |   MLIP within 2x (%) |   MLIP/DFT median ratio |   MLIP vs DFT RMSE (dex) |
|-------------------:|---------------:|------------:|-------------------:|-----------------------:|------------------------:|--------------------:|---------------------:|------------------------:|-------------------------:|
|               0.01 |            200 |         198 |               0.72 |                   1.86 |                    1.83 |                0.00 |                 0.00 |                    0.98 |                     0.09 |
|               0.10 |            200 |         200 |               1.01 |                   1.00 |                    0.99 |                5.50 |                 6.00 |                    0.98 |                     0.06 |
|               0.50 |            200 |         200 |               1.36 |                   0.43 |                    0.42 |               39.00 |                40.50 |                    0.98 |                     0.04 |
|               1.00 |            200 |         200 |               2.49 |                   0.40 |                    0.39 |               40.50 |                39.50 |                    1.00 |                     0.05 |
|               2.00 |            200 |         195 |               6.23 |                   0.52 |                    0.51 |               32.31 |                32.31 |                    1.00 |                     0.09 |

### Sensitivity to the DFT settings

E2 used non-spin-polarised PBE with Gaussian or Methfessel-Paxton smearing. On 436 structures computed with both settings, switching to the OMat24 settings changes the force RMS by 1.7% (median), 11.1% (90th percentile) and 0.448 dex at most. A factor of 2 is 0.301 dex.

Convergence of the E2 settings, changing one setting at a time on three random structures (at most 12 atoms) per system:

| changed setting                                                 |   structures |   median change (%) |   90th percentile (%) |   maximum (dex) |
|:----------------------------------------------------------------|-------------:|--------------------:|----------------------:|----------------:|
| cutoff 520 to 680 eV                                            |           24 |              0.064  |                 0.333 |         0.074   |
| denser k-points (spacing 0.30 to 0.20, metals 0.20 to 0.15 Å⁻¹) |           24 |              0.127  |                 2     |         0.0275  |
| reciprocal-space projection (LREAL off)                         |           24 |              0.0248 |                 0.268 |         0.00396 |
| other smearing scheme                                           |           24 |              0.0256 |                 0.144 |         0.00198 |
| spin polarisation (Ti/V systems)                                |            8 |              0.802  |                 2.69  |         0.0126  |

With cutoff, k-points, projection and SCF all tightened together, the force RMS changes by 0.2% (median) and 0.028 dex at most (24 structures).

## 9. Guidance scale

Test of whether the overshoot comes from the classifier-free guidance scale, without retraining: 1,000 structures per scale and in-distribution target, on the same seeds as the production run (batch 0 of every system). Forces are the median of four OMat24-trained MLIPs (UMA-S-1.2, UMA-S-1.2.1, MACE-OMAT-0 small and medium), so values differ slightly from Section 4. A structure that cannot be evaluated counts as a miss.

| guidance scale    |   within 2x at 0.1 eV/Å (%) |   within 2x at 0.5 eV/Å (%) |   within 2x at 1 eV/Å (%) |   within 2x at 2 eV/Å (%) |   all targets (%) |   median log error |   exact chemistry (%) |   exact chemistry and within 2x (%) |
|:------------------|----------------------------:|----------------------------:|--------------------------:|--------------------------:|------------------:|-------------------:|----------------------:|------------------------------------:|
| 1                 |                        5.50 |                       32.90 |                     35.20 |                     33.60 |             26.80 |               0.66 |                 80.92 |                               20.28 |
| 1.5               |                        7.90 |                       37.70 |                     38.30 |                     31.90 |             28.95 |               0.61 |                 90.90 |                               26.15 |
| 2 (used in E1-E3) |                        8.50 |                       38.70 |                     43.40 |                     32.20 |             30.70 |               0.59 |                 90.67 |                               28.05 |
| 3                 |                        7.00 |                       29.70 |                     41.80 |                     30.50 |             27.25 |               0.71 |                 88.58 |                               25.47 |
| 4                 |                        4.70 |                       26.30 |                     35.60 |                     34.60 |             25.30 |               0.79 |                 87.75 |                               23.20 |

**No tested scale improves on 2.0.** Paired by seed over all targets, the log error is significantly larger at scale 1, 3, 4 and significantly smaller at none. Guidance acts on the chemical system and the force target together: exact chemistry is highest at scale 1.5 (91%) and lowest at 1 (81%). The overshoot is therefore not an artefact of the guidance setting used in E1-E3; a scale acting on the force target alone was not tested.

## 10. Figures

- `figures/E3-A_force_response.png`
- `figures/E3-B_force_response_by_system.png`
- `figures/E3-C_force_distributions.png`
- `figures/E3-D_force_per_mlip.png`
- `figures/E3-E_chemical_fidelity.png`
- `figures/E3-F_log_error.png`
- `figures/E3-G_cross_target.png`
- `figures/E3-H_guidance_scale.png`
