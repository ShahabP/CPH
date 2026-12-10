"""Differentiable objectives used by the hybrid test-time update."""
from __future__ import annotations

import torch

from .audio import causal_convolution_block, extract_left_context


def rereverberation_loss(
    observed_block: torch.Tensor,
    previous_clean_full: torch.Tensor,
    rir: torch.Tensor,
    start: int,
    end: int,
) -> torch.Tensor:
    """Eq. (rec): ||y_block - xhat_previous * h||_2^2 on the current block."""
    context = extract_left_context(previous_clean_full, start, end, rir.numel())
    reverb_block = causal_convolution_block(context, rir, end - start)
    return torch.sum((observed_block.flatten() - reverb_block) ** 2)


def lp_residual_concentration(
    signal: torch.Tensor,
    order: int = 10,
    eps: float = 1e-8,
    diagonal_loading: float = 1e-6,
) -> torch.Tensor:
    """Differentiable order-P least-squares linear-prediction residual ratio.

    The paper specifies the LPC order and residual concentration formula but
    not the LPC solver/convention. This implementation uses regularized
    autocorrelation Yule-Walker equations and a differentiable linear solve.
    """
    x = signal.flatten()
    if x.numel() <= order + 1:
        return torch.zeros((), dtype=x.dtype, device=x.device)
    x = x - x.mean()
    r = torch.stack([
        torch.mean(x[lag:] * x[: x.numel() - lag]) if lag else torch.mean(x * x)
        for lag in range(order + 1)
    ])
    indices = torch.arange(order, device=x.device)
    toeplitz = r[(indices[:, None] - indices[None, :]).abs()]
    toeplitz = toeplitz + diagonal_loading * torch.eye(order, dtype=x.dtype, device=x.device)
    rhs = -r[1:]
    coeff = torch.linalg.solve(toeplitz, rhs)
    residual = x[order:].clone()
    for tap in range(1, order + 1):
        residual = residual + coeff[tap - 1] * x[order - tap : x.numel() - tap]
    return torch.linalg.vector_norm(residual, ord=2) / (
        torch.linalg.vector_norm(residual, ord=1) + eps
    )


def test_time_objective(
    rec_loss: torch.Tensor,
    clean_estimate: torch.Tensor,
    rec_weight: float = 1.0,
    lpc_weight: float = 0.15,
    lpc_order: int = 10,
    lpc_eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    lpc_score = lp_residual_concentration(clean_estimate, lpc_order, lpc_eps)
    return rec_weight * rec_loss - lpc_weight * lpc_score, lpc_score
