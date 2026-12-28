# E5 figure captions

**E5.1 — Generative quality benchmark.** Structural validity, uniqueness, common-reference novelty and structural diversity for C1 MatterGen, C2 ChemForceGen, and the lowest-force C3 population. Counts and denominators are stated in the corresponding table. C1 is the common deterministic generative reference, not a relaxed materials database.

**E5.2 — Analyzed sample counts across force targets.** Number of structurally valid C3 samples analyzed per chemical system and force target. Quality metrics per cell are given in `tables/e5_campaign_summary.csv`.

**E5.3 — Structural populations across force magnitudes.** PCA projections of invariant structural fingerprints, fitted once per chemical system over all force populations. Projections are qualitative; quantitative population separation uses distances in the original high-dimensional descriptor space.

**E5.4 — Physical structural descriptors.** Distributions of the minimum periodic pair distance divided by the summed covalent radii (dimensionless), volume per atom and coordination number across force targets.

**E5.5 — Structural distribution distances.** Energy distances between standardized high-dimensional fingerprint distributions for each pair of C3 force targets, reported separately per chemical system.

**E5.6 — Representative configurations.** For each system and force target, the structure whose standardized fingerprint is nearest the population's arithmetic centroid. No force information is used in the selection. Unrelaxed coordinates are retained.
