# E5 — Generative quality and structural diversity

Valid structures analyzed: 30499 of 30500 generated samples. Missing campaigns: none.

## Descriptors

Periodic descriptors use a 6 Å radial-distance histogram, cell lengths/angles, volume per atom, composition fractions and coordination statistics. PCA plots are qualitative; quantitative diversity is measured by Euclidean distances in standardized descriptor space.

## Uniqueness

| campaign                   | tolerance   |   valid |   distinct |   uniqueness |
|:---------------------------|:------------|--------:|-----------:|-------------:|
| C1b_mattergen_nomask       | default     |    4000 |       2660 |       0.665  |
| C2b_chemforcegen_nomask    | default     |    4000 |       3658 |       0.9145 |
| C3f010_chemforcegen_nomask | default     |    4000 |       3498 |       0.8745 |
| C3f050_chemforcegen_nomask | default     |    4000 |       3542 |       0.8855 |
| C3f100_chemforcegen_nomask | default     |    4000 |       3484 |       0.871  |
| C3f200_chemforcegen_nomask | default     |    4000 |       3708 |       0.927  |
| C3low_chemforcegen_nomask  | default     |    4000 |       3392 |       0.848  |
| C4f001_force_only          | default     |     500 |        500 |       1      |
| C4f010_force_only          | default     |     500 |        500 |       1      |
| C4f050_force_only          | default     |     499 |        499 |       1      |
| C4f100_force_only          | default     |     500 |        500 |       1      |
| C4f200_force_only          | default     |     500 |        500 |       1      |

At the default matcher, sample-weighted uniqueness is 66.5% for C1, 91.5% for C2, and 84.8% for lowest-force C3.

## Diversity across force targets

| campaign                   |   samples |   median_descriptor_distance |   median_nearest_neighbor |
|:---------------------------|----------:|-----------------------------:|--------------------------:|
| C1b_mattergen_nomask       |      4000 |                      7.03298 |                   2.04859 |
| C2b_chemforcegen_nomask    |      4000 |                      6.96551 |                   3.30247 |
| C3f010_chemforcegen_nomask |      4000 |                      6.68201 |                   2.88922 |
| C3f050_chemforcegen_nomask |      4000 |                      6.01856 |                   2.6366  |
| C3f100_chemforcegen_nomask |      4000 |                      6.28272 |                   2.87871 |
| C3f200_chemforcegen_nomask |      4000 |                      6.90138 |                   2.87101 |
| C3low_chemforcegen_nomask  |      4000 |                      7.73027 |                   2.94392 |

C4 diversity is reported over every sample at each target, before grouping by generated chemistry:

|   target |   samples |   median_descriptor_distance |   median_nearest_neighbor |
|---------:|----------:|-----------------------------:|--------------------------:|
|     0.01 |       500 |                      29.7202 |                   11.385  |
|     0.1  |       500 |                      35.025  |                   14.4172 |
|     0.5  |       499 |                      34.5549 |                   13.8424 |
|     1    |       500 |                      40.0443 |                   17.0861 |
|     2    |       500 |                      37.5416 |                   16.8284 |

## Cross-campaign duplicate and novelty results

Exact default-tolerance matching identified 88882 cross-campaign matching structure pairs. Directional matched-sample counts are reported separately, so the result is independent of campaign input order. The largest counts occur between C3 target populations and between MatterGen/ChemForceGen campaigns; the vast majority of generated structures remain distinct.

## Novelty at the default matching tolerance

| campaign                   |   searched |   matched |    novelty |
|:---------------------------|-----------:|----------:|-----------:|
| C2b_chemforcegen_nomask    |       2585 |       166 |   0.935783 |
| C3f010_chemforcegen_nomask |       2729 |       457 |   0.832539 |
| C3f050_chemforcegen_nomask |       2678 |       327 |   0.877894 |
| C3f100_chemforcegen_nomask |       2734 |       271 |   0.900878 |
| C3f200_chemforcegen_nomask |       2510 |       125 |   0.950199 |
| C3low_chemforcegen_nomask  |       2540 |       456 |   0.820472 |
| C4f001_force_only          |          0 |         0 | nan        |
| C4f010_force_only          |          0 |         0 | nan        |
| C4f050_force_only          |          0 |         0 | nan        |
| C4f100_force_only          |          0 |         0 | nan        |
| C4f200_force_only          |          0 |         0 | nan        |

## Approximate candidate-retrieval validation

| tolerance   |   n_queries_with_reference_group |   n_exhaustive_matches |   n_retrieved_matches |   false_negatives |    recall |
|:------------|---------------------------------:|-----------------------:|----------------------:|------------------:|----------:|
| tight       |                              396 |                     21 |                     3 |                18 | 0.142857  |
| default     |                              396 |                     37 |                     3 |                34 | 0.0810811 |
| loose       |                              396 |                     43 |                     3 |                40 | 0.0697674 |

## Novelty limitation

Novelty is now exhaustive within compatible C1 formula/atom-count groups: the descriptor shortlist is not used for the reported novelty because its validation recall was too low. The common reference is C1 restored from the deterministic E1 seed plan. This is a fair same-seed generative comparison, not a relaxed Materials Project/Alexandria corpus. The OMat24 novelty search is not exhaustive and no exhaustive novelty claim is made. C4 is not assigned a novelty result where no C1 reference configuration with the same formula and atom count exists; that is missing common-reference coverage, not proof of novelty.
