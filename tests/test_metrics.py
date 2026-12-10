import numpy as np

from neural_exp.metrics import drr_from_rir, normalized_projection_misalignment, normalized_srmr


def test_npm_is_scale_invariant():
    rng = np.random.default_rng(0)
    h = rng.normal(size=128)
    assert normalized_projection_misalignment(h, 3.7 * h) < -200


def test_npm_detects_mismatch():
    h = np.zeros(64); h[0] = 1.0
    g = np.zeros(64); g[10] = 1.0
    assert normalized_projection_misalignment(h, g) > -1e-5


def test_drr_is_high_for_single_tap():
    h = np.zeros(100); h[50] = 1.0
    assert drr_from_rir(h, 16_000) > 100


def test_srmr_normalization_clips_to_unit_interval():
    assert normalized_srmr(8.0, 4.0) == 1.0
    assert normalized_srmr(-1.0, 4.0) == 0.0


def test_effective_response_fit_recovers_short_causal_fir():
    from scipy.signal import fftconvolve
    from neural_exp.metrics import fit_effective_response

    rng = np.random.default_rng(12)
    clean = rng.normal(size=1000)
    true_response = np.array([1.0, 0.3, -0.1, 0.0, 0.0])
    enhanced = fftconvolve(clean, true_response, mode="full")[: clean.size]
    fitted = fit_effective_response(clean, enhanced, length=true_response.size)
    assert np.allclose(fitted, true_response, atol=1e-4)
