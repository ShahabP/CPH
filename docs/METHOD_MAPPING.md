# Manuscript-to-code mapping

| Manuscript component | Equation / description | Repository implementation |
|---|---|---|
| Blind signal model | y = x * h + v | `simulation.simulate_reverberant`, `audio.py` |
| Exponential prior | Eq. (decay), unit-l2 normalization | `rir.decay_rate`, `rir.exponential_prior` |
| Four lag masks | Four fixed intervals at 5, 50, 200 ms | `rir.lag_region_bounds`, `rir.expand_region_actions` |
| State | h and log-magnitude STFT features | `features.state_features` |
| Policy | Four diagonal-Gaussian action heads | `policy.FourHeadActorCritic` |
| Hybrid update | Eq. (step): clip, add policy residual, gradient step, project | `optimizer.NeuralExpEstimator.enhance` |
| Projection | Causal, unit-l2 filter set | `rir.project_causal_unit_norm` |
| Inverse filtering | Eq. (wiener) | `audio.estimate_clean_stft` (full-support zero-padded FFT) |
| Re-reverberation consistency | Eq. (rec) | `objectives.rereverberation_loss` |
| LP residual concentration | Eq. (lpc) | `objectives.lp_residual_concentration` |
| TTO objective | Eq. (tto) | `objectives.test_time_objective` and inline autograd call in `optimizer.py` |
| Step reward | Eq. (reward) | `optimizer.py` |
| Potential shaping | Eq. (shaped_reward) | `optimizer.py` |
| Actor--critic / GAE | Online updates per episode | `policy.OnlineActorCritic` |
| Iterate selection | Eq. (select): maximum episode-local normalized SRMR | `optimizer.py` |
| RT60 initialization | Ratnam et al. citation in manuscript | `rt60.estimate_rt60_energy_decay` is a documented heuristic substitute pending verification |
| TIMIT manifest | 100 signals / 20 speakers | `dataset.py`, `scripts/build_timit_manifest.py` |
| Image-source rooms | `pyroomacoustics` | `simulation.generate_room_rir` |
| DRR / NPM / PESQ / STOI | Evaluation section | `metrics.py` |

The code comments and `REPRODUCIBILITY_GAPS.md` identify where the method description does not uniquely determine an implementation.
