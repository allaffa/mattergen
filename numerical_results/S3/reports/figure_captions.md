# S3 figure captions

**S3.1 Fault-resilience capabilities.** Observed detection, localization, supported automatic recovery, coherent termination and checkpoint restart for controlled scenarios. “Not supported” and “not applicable” are not represented as failed measurements, and unexecuted scenarios remain “not tested.”

**S3.2 Recovery timeline.** Actual optimizer steps and scheduler time from uninterrupted training, the last valid step-50 checkpoint, the controlled interruption at step 65, lost progress and restart to step 100.

**S3.3 Fault detection and recovery overhead.** Measured data-read recovery latency and additional training-stage runtime for scenarios where recovery is implemented and demonstrated.

**S3.4 Rank-level straggler detection.** Per-rank data-stage timing at the injected step, with the affected rank highlighted. Whole-step timing is shown separately because DDP collectives can equalize total elapsed time and obscure the originating stage.
