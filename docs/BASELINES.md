# Baseline implementation status

This repository avoids inventing baseline configurations where the manuscript does not fully define them.

| Baseline | Code status | Notes |
|---|---|---|
| Spectral subtraction | Implemented (reference approximation) | Magnitude subtraction using low-energy frames and a spectral floor. Confirm Polack decay model and exact gain calculation against the experiment source. |
| Decision-directed Wiener | Implemented (reference approximation) | Uses alpha=0.98 and low-energy noise PSD estimate. Confirm exact decision-directed SNR recursion and PSD aggregation. |
| LMS | Disabled | The manuscript lists L/4 taps, mu=0.01, power normalization, and impulse initialization, but does not define the desired response, regressor, delay, or enhanced-output mapping. `lms_dereverberation` raises `NotImplementedError` intentionally. |
| WPE | Optional adapter | `nara-wpe` dependency; configured with taps=10, delay=3, iterations=3. The exact STFT statistics mode and complex input convention should be verified. |
| RemixIT | External checkpoint required | No model is bundled. Pin the official checkpoint hash, inference repository commit, sample rate, chunking, and normalization before adding an adapter. |
| BUDDy | External checkpoint required | No model is bundled. Pin NCSN++M checkpoint, code commit, diffusion/sampler parameters, and all inference settings before adding an adapter. |
| Oracle-RIR | Metric/reference path | Use the simulated true RIR with the same regularized inverse-filter routine. This is an oracle condition, not a deployable method. |

The aggregate values in `reports/manuscript_reported_results.csv` are transcribed from the manuscript and are not computed by these baseline functions.
