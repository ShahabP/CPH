"""Fixed-size state features for variable-length utterance episodes."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import AudioConfig, PolicyConfig


def state_features(
    rir: torch.Tensor,
    observed_episode: torch.Tensor,
    audio_cfg: AudioConfig,
    policy_cfg: PolicyConfig,
) -> torch.Tensor:
    """Encode an RIR and episode observation into a fixed-size state vector.

    The paper specifies log-magnitude STFT features with per-episode mean
    normalization but does not specify how variable frame counts or filter
    lengths are converted to fixed-size network inputs. We use RIR adaptive
    pooling plus temporal mean/std of normalized log-magnitude bins.
    """
    y = observed_episode.flatten()
    window = torch.hann_window(
        audio_cfg.win_length, periodic=True, dtype=y.dtype, device=y.device
    )
    spectrum = torch.stft(
        y,
        n_fft=audio_cfg.n_fft,
        hop_length=audio_cfg.hop_length,
        win_length=audio_cfg.win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    magnitude = spectrum.abs()
    magnitude = magnitude / magnitude.mean().clamp_min(audio_cfg.eps)
    log_magnitude = torch.log(magnitude.clamp_min(audio_cfg.eps))
    mean = log_magnitude.mean(dim=1)
    std = log_magnitude.std(dim=1, unbiased=False)
    rir_summary = F.adaptive_avg_pool1d(
        rir.flatten().view(1, 1, -1), policy_cfg.rir_pool_bins
    ).flatten()
    return torch.cat([rir_summary, mean, std], dim=0)
