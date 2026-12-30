# S1 figure captions

**S1.1 Aggregate atomic throughput.** Median steady-state atoms processed per second across the measured 100-step window for each allocation, with the range across independent trials. Ideal lines extend each platform's measured fully occupied one-node baseline. Horizontal and vertical axes are logarithmic.

**S1.2 Weak-scaling efficiency.** Atomic-throughput-based weak-scaling efficiency, $Q_{atoms}(P)/[(P/P_0)Q_{atoms}(P_0)]$, with the one-node fully occupied allocation as $P_0$. Efficiency is not capped at 100%.

**S1.3 Optimizer-step time.** Median slowest-rank wall time per optimizer update during the measured window. The ideal weak-scaling response is constant step time as nodes increase.

**S1.4 Workload distribution.** Per-rank atoms, GemNet graph edges and elapsed step time at representative node counts. Boxplots identify workload imbalance and timing stragglers without averaging rank heterogeneity away.
