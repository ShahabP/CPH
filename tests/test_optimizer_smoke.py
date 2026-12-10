import numpy as np

from neural_exp import Config, NeuralExpEstimator


def test_optimizer_runs_on_short_synthetic_signal():
    cfg = Config.from_yaml("configs/smoke.yaml")
    cfg.optimization.episode_seconds = 0.25
    cfg.optimization.steps_per_episode = 1
    cfg.policy.rir_pool_bins = 32
    cfg.policy.encoder_hidden = 64
    cfg.policy.head_hidden = 32
    cfg.policy.action_bins = 16
    cfg.rir.filter_lengths = [4096]
    fs = cfg.audio.sample_rate
    t = np.arange(8000, dtype=np.float32) / fs
    clean = 0.2 * np.sin(2 * np.pi * 180 * t)
    h = np.zeros(4096, dtype=np.float32); h[0] = 1.0; h[150] = 0.2
    y = np.convolve(clean, h)[:clean.size].astype(np.float32)
    estimator = NeuralExpEstimator(cfg, allow_test_proxy=True)
    result = estimator.enhance(y, rt60_estimate=0.35)
    assert result.enhanced.shape == y.shape
    assert result.rir.shape == (4096,)
    assert np.isclose(np.linalg.norm(result.rir), 1.0, atol=1e-4)
    assert np.all(np.isfinite(result.enhanced))
    assert result.selected_episode >= 1
