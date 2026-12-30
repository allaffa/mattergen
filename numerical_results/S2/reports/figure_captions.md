# S2 figure captions

**S2.1 Strong-scaling speedup.** Median speedup for the fixed 384-structure Aurora workload relative to one fully occupied node, with the ideal $P/P_0$ reference. Other platforms use their own fixed workloads when the same workload is infeasible.

**S2.2 Strong-scaling efficiency.** Median strong-scaling efficiency, $(T_{P_0}/T_P)/(P/P_0)$, relative to one fully occupied node.

**S2.3 Fixed-workload runtime.** Median measured time to process the fixed 100-step workload. This is short-run time-to-solution, not full model time-to-convergence.

**S2.4 Resource consumption.** Node-hours for the measured fixed workload, used to identify runtime-resource tradeoffs. The S2 protocol uses `per_atom_mean` normalization and deterministic per-sample diffusion corruption so sample composition, atom totals and graph-edge workloads remain comparable across node counts.
