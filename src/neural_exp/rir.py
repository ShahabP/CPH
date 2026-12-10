"""RIR priors, lag masks, projection and simulator-alignment diagnostics."""
from __future__ import annotations

import numpy as np
import torch


def decay_rate(rt60_seconds: float, sample_rate: int) -> float:
    if rt60_seconds <= 0 or sample_rate <= 0:
        raise ValueError("RT60 and sample rate must be positive")
    return float(3.0 * np.log(10.0) / (rt60_seconds * sample_rate))


def exponential_prior(
    length: int, rt60_seconds: float, sample_rate: int,
    *, device: torch.device | None = None, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if length <= 0:
        raise ValueError("length must be positive")
    rate = decay_rate(rt60_seconds, sample_rate)
    indices = torch.arange(length, dtype=dtype, device=device)
    prior = torch.exp(-rate * indices)
    norm = torch.linalg.vector_norm(prior)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("Exponential prior normalization failed")
    return prior / norm


def lag_region_bounds(length: int, sample_rate: int):
    """Return half-open tap-index bounds for 0-5, 5-50, 50-200, >=200 ms."""
    points = [
        0,
        int(round(0.005 * sample_rate)),
        int(round(0.050 * sample_rate)),
        int(round(0.200 * sample_rate)),
        int(length),
    ]
    if points[-2] >= length:
        raise ValueError("Filter is too short for the fixed 200-ms lag boundary")
    return [(points[i], points[i + 1]) for i in range(4)]


def expand_region_actions(
    compact_actions: torch.Tensor, length: int, sample_rate: int
) -> torch.Tensor:
    """Expand four compact control vectors to the L-tap residual.

    The manuscript does not specify head-output dimensionality. This repo uses
    a fixed number of control bins per region and linearly interpolates them.
    """
    if compact_actions.ndim != 2 or compact_actions.shape[0] != 4:
        raise ValueError("compact_actions must have shape [4, action_bins]")
    residual = torch.zeros(length, dtype=compact_actions.dtype, device=compact_actions.device)
    for head, (start, end) in enumerate(lag_region_bounds(length, sample_rate)):
        region = compact_actions[head].view(1, 1, -1)
        expanded = torch.nn.functional.interpolate(
            region, size=end - start, mode="linear", align_corners=True
        ).view(-1)
        residual[start:end] = expanded
    return residual


def project_causal_unit_norm(
    candidate: torch.Tensor,
    fallback: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Project the nonnegative-lag vector onto the unit-l2 sphere.

    Causality is represented by storing only nonnegative lags. For a near-zero
    candidate, use the previous feasible filter (or an impulse) as safeguard.
    """
    candidate = torch.nan_to_num(candidate.flatten(), nan=0.0, posinf=0.0, neginf=0.0)
    norm = torch.linalg.vector_norm(candidate)
    if not torch.isfinite(norm) or float(norm.detach().cpu()) <= eps:
        if fallback is not None:
            candidate = torch.nan_to_num(fallback.flatten(), nan=0.0, posinf=0.0, neginf=0.0)
            norm = torch.linalg.vector_norm(candidate)
        if not torch.isfinite(norm) or float(norm.detach().cpu()) <= eps:
            candidate = torch.zeros_like(candidate)
            candidate[0] = 1.0
            return candidate
    return candidate / norm


def truncate_with_half_hann(rir: np.ndarray, length: int, fade_ms: float, sample_rate: int):
    rir = np.asarray(rir, dtype=np.float64).flatten()
    if length <= 0:
        raise ValueError("length must be positive")
    out = np.zeros(length, dtype=np.float64)
    copied = min(length, rir.size)
    out[:copied] = rir[:copied]
    fade = min(copied, max(1, int(round(fade_ms * sample_rate / 1000.0))))
    if fade > 1:
        # Falling half-cosine: 1 at start of fade, 0 at the final tap.
        phase = np.linspace(0.0, np.pi, fade)
        out[copied - fade:copied] *= 0.5 * (1.0 + np.cos(phase))
    return out.astype(np.float32)


def rir_peak_and_geometric_delay(rir: np.ndarray, distance_m: float, sample_rate: int, sound_speed: float = 343.0):
    rir = np.asarray(rir).flatten()
    peak_index = int(np.argmax(np.abs(rir))) if rir.size else -1
    geometric_index = int(round(distance_m * sample_rate / sound_speed))
    return {
        "peak_index": peak_index,
        "geometric_index": geometric_index,
        "peak_minus_geometric_samples": peak_index - geometric_index,
        "peak_delay_ms": 1000.0 * peak_index / sample_rate if peak_index >= 0 else None,
        "geometric_delay_ms": 1000.0 * distance_m / sound_speed,
    }
