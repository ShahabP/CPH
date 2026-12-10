# Validation status

This file records software checks performed on the reference implementation. It is not evidence that the manuscript-scale benchmark has been reproduced.

## Checks passed

- Unit test suite: 16 tests passed on the development environment.
- `python scripts/run_smoke_test.py`: passed using the explicitly labelled proxy reward.
- `neural-exp --help`: console entry point loads and displays its arguments.
- Python byte-compilation: `python -m compileall -q src scripts tests` completed without errors.
- Synthetic end-to-end check: one generated image-source room, one temporary WAV/manifest entry, and one 4096-tap benchmark configuration completed and wrote a result CSV. The run used the test-only proxy reward and is not a paper result.
- Classical-baseline path: spectral subtraction and decision-directed Wiener baseline paths completed on the same synthetic check; the output-only effective-response DRR routine ran.
- RIR-onset diagnostic: a one-room check generated the lag-region energy CSV.

## Not validated

- The complete 100-utterance x 50-room x 4-filter-length x 3-seed benchmark.
- Exact reproduction of the paper's TIMIT manifest or simulated room set.
- The exact RT60 estimator cited in the manuscript.
- Paper-mode SRMR reward, because the manuscript does not provide the numerical `S_max` value or every SRMR implementation setting.
- Exact reproduction of the policy/action/state architecture and actor--critic update controls where the manuscript is underspecified.
- External baseline checkpoint parity, LMS, measured-room data, or repeated timing statistics.

Run `pytest` and `python scripts/run_smoke_test.py` after installation. Do not interpret a successful smoke test as reproduction of the published aggregate metrics.
