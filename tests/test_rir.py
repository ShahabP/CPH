import numpy as np
import torch

from neural_exp.rir import (
    decay_rate,
    exponential_prior,
    lag_region_bounds,
    project_causal_unit_norm,
    truncate_with_half_hann,
)


def test_decay_rate_hits_minus_60_db_amplitude_at_rt60():
    fs, rt60 = 16_000, 0.6
    rate = decay_rate(rt60, fs)
    value = np.exp(-rate * rt60 * fs)
    assert np.isclose(20 * np.log10(value), -60.0, atol=1e-8)


def test_exponential_prior_is_unit_norm_and_monotonic():
    h = exponential_prior(4096, 0.5, 16_000)
    assert torch.isclose(torch.linalg.vector_norm(h), torch.tensor(1.0), atol=1e-6)
    assert torch.all(h[:-1] >= h[1:])


def test_four_lag_regions_have_manuscript_lengths():
    regions = lag_region_bounds(4096, 16_000)
    assert [(b - a) for a, b in regions] == [80, 720, 2400, 896]


def test_projection_handles_normal_and_zero_filters():
    x = torch.tensor([3.0, 4.0, 0.0])
    y = project_causal_unit_norm(x)
    assert torch.isclose(torch.linalg.vector_norm(y), torch.tensor(1.0))
    z = project_causal_unit_norm(torch.zeros(3), fallback=x)
    assert torch.isclose(torch.linalg.vector_norm(z), torch.tensor(1.0))


def test_half_hann_fade_falls_to_zero_at_final_sample():
    h = np.ones(1000, dtype=np.float32)
    faded = truncate_with_half_hann(h, 1000, 10.0, 16_000)
    assert faded[-1] == 0.0
    assert faded[-2] > faded[-1]
    assert np.all(faded[:-160] == 1.0)
