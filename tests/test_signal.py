import numpy as np
import torch

from neural_exp.audio import causal_convolution_block, estimate_clean_stft
from neural_exp.config import AudioConfig, RewardConfig
from neural_exp.objectives import lp_residual_concentration, rereverberation_loss


def test_context_convolution_matches_full_causal_convolution():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    h = torch.tensor([1.0, 0.5, -0.25])
    start, end = 2, 5
    context = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    got = causal_convolution_block(context, h, end - start)
    full = np.convolve(x.numpy(), h.numpy())[:x.numel()]
    assert np.allclose(got.numpy(), full[start:end])


def test_lp_concentration_is_finite_and_differentiable():
    t = torch.arange(1000, dtype=torch.float32)
    x = torch.sin(0.1 * t).requires_grad_(True)
    score = lp_residual_concentration(x, order=10)
    score.backward()
    assert torch.isfinite(score)
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))


def test_stft_inverse_filter_returns_original_length_and_finite_values():
    torch.manual_seed(1)
    y = torch.randn(1600)
    h = torch.zeros(1024); h[0] = 1.0; h[20] = 0.1
    cfg = AudioConfig()
    reward = RewardConfig(low_energy_fraction=0.1, inverse_floor=1e-6)
    x = estimate_clean_stft(y, h, cfg, reward)
    assert x.shape == y.shape
    assert torch.all(torch.isfinite(x))


def test_rereverberation_loss_has_gradient_wrt_rir():
    xprev = torch.randn(200)
    h = torch.zeros(32); h[0] = 1.0
    h = h.requires_grad_(True)
    start, end = 80, 120
    y = torch.randn(end-start)
    loss = rereverberation_loss(y, xprev, h, start, end)
    grad = torch.autograd.grad(loss, h)[0]
    assert torch.isfinite(loss)
    assert torch.all(torch.isfinite(grad))


def test_inverse_filter_gradient_reaches_taps_beyond_512_samples():
    torch.manual_seed(2)
    y = torch.randn(1200)
    h = torch.zeros(4096)
    h[0] = 1.0
    h[1000] = 0.1
    h.requires_grad_(True)
    estimate = estimate_clean_stft(y, h, AudioConfig(), RewardConfig())
    loss = estimate.square().mean()
    gradient = torch.autograd.grad(loss, h)[0]
    assert estimate.shape == y.shape
    assert abs(float(gradient[1000])) > 0.0
