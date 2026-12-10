# Experiment protocol

## Single-utterance pipeline

1. Load a mono reverberant signal and resample to 16 kHz if required.
2. Estimate RT60 from the reverberant observation (the exact Ratnam estimator remains to be confirmed).
3. Initialize a unit-l2 exponential filter of the configured length.
4. Split the recording into consecutive 0.5 s blocks. For each block, retain L-1 samples of left context for causal re-reverberation.
5. At each of 15 optimization steps, encode the current filter and current observation block, sample a four-head policy action, compute the differentiable TTO gradient, clip the policy residual, update the filter, and project it to unit l2 norm.
6. Re-estimate speech through regularized STFT-domain inverse filtering. Compute SRMR, LP concentration, re-reverberation loss, reward, and shaped reward.
7. Update actor and critic after the episode rollout, then carry the filter and policy parameters to the next block.
8. Select the candidate filter using maximum normalized SRMR evaluated on its episode block. Apply that filter to the full utterance.

## Room grid

The manuscript's broad simulation ranges are represented in `configs/paper.yaml`. `generate_room_grid.py` creates room RIRs and saves the realized configuration; `run_benchmark.py` crosses room RIRs, TIMIT manifest entries, and filter lengths. For the manuscript grid, room seeds should be 42, 123, and 456 only if those were the actual seeds used; update this list to the archived original values if different.

The room generator samples dimensions and scalar wall absorption independently within the stated ranges. This is an operational sampler, not a recovered copy of the original room-generation procedure. Room class counts and category assignment need exact confirmation.

## Filter-length comparison

By default, the benchmark truncates each stored RIR to the selected L before convolving it with the clean signal, matching the manuscript's described joint protocol. This means that changing L changes both the observed signal and the estimator support. It is not a fixed-input filter-support study.

To conduct the controlled support experiment recommended in the discussion, generate every observation from a common full-length RIR and vary only the estimator's active support. That separate study should be saved under a distinct experiment name.

## Result integrity

Each result row must retain room ID, seed, utterance ID, filter length, RT60 estimate, RTF, and all available metrics. The exact manifests, config YAML, output logs, software environment, and commit SHA should be archived with the CSV. Do not average over the 600 room-length-seed cells as though they were independent replicates without a hierarchical/clustered analysis.
