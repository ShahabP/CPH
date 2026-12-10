# Reproducibility and implementation gaps

This document separates settings explicitly stated in the manuscript from choices introduced by this reference implementation. Resolve and archive these items before describing the repository as an exact reproduction.

## Critical items

1. **Exact blind RT60 estimator.** The manuscript cites Ratnam et al. (2003) but does not give the algorithmic settings or code. `rt60.py` currently supplies a transparent frame-energy decay heuristic with a documented fallback. Confirm the estimator implementation, frequency bands, fitting range, speech-activity handling, and clipping used for the reported experiments.
2. **SRMR normalization constant.** `S_max` in Eq. (srmr) is required but not numerically stated. `configs/paper.yaml` intentionally leaves `reward.srmr_max: null`; paper-mode execution fails until it is supplied. Also confirm SRMRpy version, mode (`fast` or original), normalization flag, cochlear filter count, and any input conditioning.
3. **Action-head dimensionality.** The manuscript says that the action is represented in the L-tap filter space, but does not state whether each head emits a full-length masked vector or a compact region-specific vector. This repository uses 128 compact controls per region, linearly interpolated to its lag interval. This is a new, explicit implementation choice.
4. **State dimensionality.** The manuscript specifies log-magnitude STFT features but does not state how variable frame counts and different RIR lengths are mapped to fixed-size network inputs. Here, the RIR is adaptive-average-pooled to 256 values, while each frequency bin is represented by temporal mean and standard deviation of normalized log magnitude. Confirm the original encoder input construction.
5. **Gradient through LPC score.** Eq. (TTO) contains `-w_lpc S_lpc`, but the printed gradient expression gives only the re-reverberation derivative. This implementation differentiates through the regularized Yule-Walker LPC solver and inverse filter. Confirm whether the original code did so or detached this term.
6. **Actor--critic update.** The paper does not provide actor/critic loss coefficients, minibatch handling, update epochs, advantage normalization, or bootstrap details. This repository uses a full 15-step rollout, one update epoch by default, actor loss coefficient 1, critic coefficient 0.5, and no advantage normalization. These are configurable implementation choices.
7. **Projection implementation.** The paper states causal, unit-l2 projection but does not give the exact numerical routine. Because only nonnegative-lag taps are stored, this code normalizes the vector and falls back to the prior/current filter if its norm is near zero.

## Other important items

8. **Inverse-filter transform length.** The manuscript gives a frequency-domain inverse-filter expression but does not state the transform length or block/overlap convention. This implementation uses a zero-padded whole-utterance FFT with length at least N+L-1 so every RIR tap contributes; the low-energy spectral floor is estimated using the stated 512-point/256-hop short-time analysis and interpolated onto the full inverse-filter frequency grid. Confirm whether this matches the original code.
9. **Episode processing.** This implementation re-estimates the full utterance after each RIR update, then evaluates the episode block and re-reverberates the source estimate using L-1 left-context samples. Confirm whether the original implementation used full-utterance or block-local inverse filtering.
10. **LPC method.** The manuscript specifies order P=10 and the residual ratio but not the predictor solver, autocorrelation convention, pre-emphasis, windowing, or regularization. This repository uses a differentiable regularized autocorrelation/Yule-Walker solve.
11. **Room-generation distribution.** Broad room dimension, absorption, and source-distance ranges are given, as are room-class counts. Exact distributions within those bounds, class-specific definitions, random seeds, source/microphone placement distributions, sound speed, max image-source order, and room acceptance/rejection rules are not fully specified. The generator archives each realization but does not claim to recreate the manuscript's exact rooms.
12. **RIR alignment.** The manuscript's separate diagnostic suggests a global fractional-delay offset and geometric propagation delay, but it does not confirm the convention of the exact evaluation RIRs. The simulator defaults to preserving delay; verify against the actual evaluation RIR arrays. `align_peak` is an explicit diagnostic alternative and should not be used to reproduce results unless confirmed.
13. **Filter-length protocol.** The paper says the reference RIR is truncated to L before observation generation. The benchmark runner follows that joint protocol by truncating/fading the RIR for each L. A fixed-observation support study is a separate experiment and is not included in the reported design.
14. **Random seeds and sample manifest.** The manuscript reports three seeds and 100 TIMIT utterances/20 speakers but does not list exact file IDs or seed assignments. The manifest builder chooses the first five sorted files from each of the first 20 sorted speakers; this is a deterministic replacement sample, not necessarily the paper sample.
15. **Noise.** Additive noise is included in the signal model but the level is not varied and no specific noise level is given. The default benchmark is noiseless; optional AWGN is provided only in the simulation helper.
16. **LMS.** The desired response, regressor, prediction delay, and output mapping are not sufficiently specified. The LMS baseline is therefore deliberately disabled rather than inventing a blind LMS setup.
17. **RemixIT and BUDDy.** Exact checkpoint IDs/hashes, inference code commits, sampling configurations, audio normalization, and runtime measurement procedure must be archived. The repository does not pretend that an arbitrary checkpoint is equivalent.
18. **Evaluation details.** Confirm PESQ mode, STOI library/version, alignment/trimming, DRR peak/window convention, NPM zero/scale handling, and how output-only effective-response DRR values are generated.
19. **Statistical aggregation.** The source manuscript gives descriptive aggregate and room-level values but not the full per-utterance/per-room/per-seed raw observations or exact weighting. The paper's conditional intervals are not paired method comparisons. Use paired room-clustered bootstrap or a hierarchical model for new inferential claims.
20. **RTF measurements.** The manuscript reports a single timing run per method. This repository records per-run time, but repeat measurements with warm-up, CUDA synchronization, and per-utterance/filter-length summaries are required for defensible timing comparisons.

## Repository choices currently made

| Item | Current reference-implementation choice | Status |
|---|---|---|
| Actor output | 128 values per head, interpolated to its lag region | Not specified in paper |
| State | 256 pooled RIR values + 2 x 257 STFT statistics | Not specified in paper |
| LPC estimator | Regularized autocorrelation/Yule-Walker | Not specified in paper |
| Actor--critic | 1 rollout epoch; critic coefficient 0.5; no advantage normalization | Not specified in paper |
| RT60 estimator | Frame-energy decay heuristic | Not the cited exact implementation |
| Inverse filter | Whole-utterance FFT, length >= N+L-1; spectral floor interpolated from 512-point STFT | Transform convention not specified in paper |
| Inverse floor | Per-frequency mean power over lowest-energy 10% frames; floor 1e-6 | One operational interpretation |
| RIR alignment | Preserve generated delays | Verify against exact evaluation RIRs |
| Simulation rooms | Uniform dimensions and absorption draws in stated ranges | Exact class construction unavailable |
| Noise | Off unless explicitly requested | Manuscript noise level absent |

## Submission gate

Before claiming the results in the manuscript are reproduced, archive:

- the exact commit of this repository;
- the exact 100-file TIMIT manifest;
- all generated RIRs and room metadata;
- the numerical `S_max` and exact SRMR settings;
- the RT60 estimator code/version;
- the full actor--critic/action/state/projection configuration;
- baseline checkpoint hashes and their inference code commits;
- per-utterance raw metric outputs and aggregation scripts;
- repeated timing logs and hardware/software versions.
