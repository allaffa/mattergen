# E4 — Joint physical conditioning

## Scope and denominator

This report uses every requested C3 configuration in the denominator. Invalid structures, generation failures, chemical mismatches and missing physical evaluations are therefore counted as unsuccessful joint generation.

## Force conditioning and chemical fidelity

Median paired change in exact chemical fidelity is -0.40 percentage points. 11 comparisons show degradation, 4 improvement and 25 do not exclude zero. Thus adding force conditioning does not create a uniform loss of chemistry, but target- and system-specific effects remain.

## C3 force control

| campaign                   |   target_force_rms | system_id   |    n |   n_evaluated |   mean_force |   median_force |   median_force_ci_lo |   median_force_ci_hi |   q25_force |   q75_force |      mae |   mae_ci_lo |   mae_ci_hi |     rmse |   median_log_error |   typical_fold_error |   relative_bias |   structural_valid |   evaluated |
|:---------------------------|-------------------:|:------------|-----:|--------------:|-------------:|---------------:|---------------------:|---------------------:|------------:|------------:|---------:|------------:|------------:|---------:|-------------------:|---------------------:|----------------:|-------------------:|------------:|
| C3low_chemforcegen_nomask  |               0.01 | ALL         | 4000 |          4000 |     1.02365  |       0.367299 |             0.355312 |             0.378018 |    0.187354 |    0.626241 | 1.01373  |    0.787438 |    1.26278  |  8.20745 |           1.56502  |             36.7299  |       35.7299   |                  1 |           1 |
| C3f010_chemforcegen_nomask |               0.1  | ALL         | 4000 |          4000 |     1.13839  |       0.389725 |             0.379288 |             0.400965 |    0.235123 |    0.652229 | 1.04282  |    0.751891 |    1.38013  | 10.5062  |           0.593209 |              3.91931 |        2.89725  |                  1 |           1 |
| C3f050_chemforcegen_nomask |               0.5  | ALL         | 4000 |          4000 |     0.987632 |       0.723009 |             0.711232 |             0.73606  |    0.553535 |    0.99188  | 0.521906 |    0.44915  |    0.609652 |  2.68028 |           0.1745   |              1.49452 |        0.446018 |                  1 |           1 |
| C3f100_chemforcegen_nomask |               1    | ALL         | 4000 |          4000 |     1.7096   |       1.24036  |             1.22429  |             1.25506  |    0.963268 |    1.65547  | 0.83498  |    0.706449 |    0.995399 |  4.91883 |           0.135407 |              1.36586 |        0.240357 |                  1 |           1 |
| C3f200_chemforcegen_nomask |               2    | ALL         | 4000 |          4000 |     4.29872  |       2.42202  |             2.37811  |             2.46745  |    1.74912  |    3.31386  | 2.68109  |    2.19757  |    3.25593  | 17.3763  |           0.154878 |              1.42849 |        0.211009 |                  1 |           1 |

## C4 force control

| campaign          |   target_force_rms | system_id   |   n |   n_evaluated |   mean_force |   median_force |   median_force_ci_lo |   median_force_ci_hi |   q25_force |   q75_force |       mae |   mae_ci_lo |   mae_ci_hi |       rmse |   median_log_error |   typical_fold_error |   relative_bias |   structural_valid |   evaluated |
|:------------------|-------------------:|:------------|----:|--------------:|-------------:|---------------:|---------------------:|---------------------:|------------:|------------:|----------:|------------:|------------:|-----------:|-------------------:|---------------------:|----------------:|-------------------:|------------:|
| C4f001_force_only |               0.01 | ALL         | 500 |           500 |     0.166015 |      0.0814718 |            0.0727549 |            0.0916343 |   0.0479409 |    0.154689 |  0.156039 |    0.118165 |    0.206214 |   0.589065 |          0.911007  |              8.14718 |      7.14718    |              1     |       1     |
| C4f010_force_only |               0.1  | ALL         | 500 |           500 |     0.256494 |      0.1785    |            0.162116  |            0.194029  |   0.105969  |    0.285768 |  0.168828 |    0.140831 |    0.207746 |   0.407163 |          0.279657  |              1.90396 |      0.784998   |              1     |       1     |
| C4f050_force_only |               0.5  | ALL         | 500 |           499 |     0.576268 |      0.496491  |            0.477006  |            0.508818  |   0.42055   |    0.624818 |  0.16162  |    0.13129  |    0.209626 |   0.503404 |          0.0809454 |              1.20488 |     -0.00701849 |              0.998 |       0.998 |
| C4f100_force_only |               1    | ALL         | 500 |           500 |     1.21816  |      1.05518   |            1.0273    |            1.08738   |   0.936247  |    1.29711  |  0.314776 |    0.264417 |    0.37359  |   0.736058 |          0.0716341 |              1.17933 |      0.0551772  |              1     |       1     |
| C4f200_force_only |               2    | ALL         | 500 |           500 |    18.2552   |      2.26228   |            2.18409   |            2.38413   |   1.84751   |    3.05515  | 16.5538   |    2.1946   |   39.7739   | 225.342    |          0.115045  |              1.3033  |      0.131138   |              1     |       1     |

Across C3 in-distribution targets, the median evaluated/requested force is 1.34. C4 has rank correlation 1.0 between requested and median evaluated force, but its composition differs from C3; the aggregate ranking cannot isolate an effect of chemical conditioning.

## Joint success at relative tolerances

| kind     |   tolerance |   joint |
|:---------|------------:|--------:|
| relative |         0.1 | 0.08905 |
| relative |         0.2 | 0.1717  |
| relative |         0.3 | 0.2448  |
| relative |         0.5 | 0.3512  |
| relative |         1   | 0.4889  |

C4 is compared only as an aggregate force-only population. C3/C4 composition differs, so this is not an isolated effect of chemical conditioning. The exact-chemistry plus atom-count matching procedure found only 2 paired configurations across 1 system/target cells; no broad chemistry-matched claim is made.

## Failure attribution

Joint success is not limited by a single universal failure mode. Structural validity is close to complete in C3; chemical mismatch remains material in the model-only OOD chemistry, while force-target miss dominates at 0.01 and 0.1 eV/Å. At 0.5 eV/Å and above, the main residual is moderate force overshoot rather than generation failure.

## DFT check

The C3 DFT subset is conditional on exact chemistry and structural validity. It is not used as an unbiased estimate for the whole requested population. There are 440 C3 system/target/tolerance entries from converged DFT calculations. E3 provided a stratified random DFT subset and no separate high-MLIP-disagreement or large-error subset; those requested E4 comparisons are therefore unavailable and are not fabricated.

See `metrics/` and `tables/` for sample-level aggregates and uncertainty intervals.

