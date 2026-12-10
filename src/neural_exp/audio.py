"""Audio I/O, resampling, STFT-domain inverse filtering and episode helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from .config import AudioConfig, RewardConfig


def load_audio(path: str | Path, target_sr: int = 16_000) -> np.ndarray:
    signal, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    if sample_rate != target_sr:
        from math import gcd
        divisor = gcd(int(sample_rate), int(target_sr))
        signal = resample_poly(signal, target_sr // divisor, sample_rate // divisor)
    signal = np.asarray(signal, dtype=np.float32)
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError(f"Audio file {path} is empty or contains non-finite values")
    return signal


def save_audio(path: str | Path, signal: np.ndarray, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if not np.isfinite(peak):
        raise ValueError("Cannot write audio containing non-finite values")
    sf.write(str(path), signal, sample_rate, subtype="PCM_24")


def as_tensor(signal: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(signal, torch.Tensor):
        return signal.to(device=device, dtype=torch.float32).flatten()
    return torch.as_tensor(np.asarray(signal), dtype=torch.float32, device=device).flatten()


def _noise_psd_from_low_energy_frames(
    spectrum: torch.Tensor, fraction: float, floor: float
) -> torch.Tensor:
    """Estimate a per-frequency floor from the lowest-energy STFT frames.

    The manuscript states that the lowest-energy 10% of frames are used, but
    does not give the exact aggregation. This implementation ranks frames by
    broadband energy and averages their power independently at each bin.
    """
    power = spectrum.abs().square()
    frame_energy = power.mean(dim=0)
    count = max(1, int(np.ceil(float(fraction) * power.shape[1])))
    selected = torch.topk(frame_energy, k=count, largest=False).indices
    return power[:, selected].mean(dim=1).clamp_min(float(floor))


def estimate_clean_stft(
    observed: torch.Tensor,
    rir: torch.Tensor,
    audio_cfg: AudioConfig,
    reward_cfg: RewardConfig,
) -> torch.Tensor:
    """Apply the regularized inverse-filter expression over the full RIR support.

    The manuscript specifies a frequency-domain inverse filter but does not
    identify the transform length. Using the 512-point state STFT here would
    truncate every RIR longer than 512 taps. This implementation therefore
    uses a zero-padded whole-utterance FFT with length >= N+L-1 (linear-convolution
    support), while the lowest-energy 10% of 512-point short-time frames provide
    a per-frequency regularization estimate that is interpolated to the full
    transform grid. This is an explicit, documented interpretation rather
    than a claim about the unavailable original implementation.
    """
    observed = observed.flatten()
    rir = rir.flatten()
    required = observed.numel() + rir.numel() - 1
    fft_length = 1 << int(np.ceil(np.log2(max(required, audio_cfg.n_fft))))

    # Short-time noise-floor estimate at the state-feature frequency grid.
    window = torch.hann_window(
        audio_cfg.win_length, periodic=True, dtype=observed.dtype, device=observed.device
    )
    short_spectrum = torch.stft(
        observed,
        n_fft=audio_cfg.n_fft,
        hop_length=audio_cfg.hop_length,
        win_length=audio_cfg.win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    coarse_noise_psd = _noise_psd_from_low_energy_frames(
        short_spectrum,
        reward_cfg.low_energy_fraction,
        reward_cfg.inverse_floor,
    )
    noise_psd = F.interpolate(
        coarse_noise_psd.view(1, 1, -1),
        size=fft_length // 2 + 1,
        mode="linear",
        align_corners=True,
    ).view(-1)

    observed_spectrum = torch.fft.rfft(observed, n=fft_length)
    response = torch.fft.rfft(rir, n=fft_length)
    denominator = response.abs().square() + noise_psd
    estimate_spectrum = response.conj() * observed_spectrum / denominator
    estimate = torch.fft.irfft(estimate_spectrum, n=fft_length)[: observed.numel()]
    return estimate


def estimate_clean(
    observed: np.ndarray | torch.Tensor,
    rir: np.ndarray | torch.Tensor,
    audio_cfg: AudioConfig,
    reward_cfg: RewardConfig,
    device: torch.device | None = None,
) -> torch.Tensor:
    if device is None:
        device = torch.device("cpu")
    y = as_tensor(observed, device)
    h = as_tensor(rir, device)
    return estimate_clean_stft(y, h, audio_cfg, reward_cfg)


def episode_ranges(n_samples: int, sample_rate: int, duration_s: float):
    block = max(1, int(round(sample_rate * duration_s)))
    for start in range(0, n_samples, block):
        yield start, min(n_samples, start + block)


def extract_left_context(
    signal: torch.Tensor, start: int, end: int, filter_length: int
) -> torch.Tensor:
    """Return [L-1 left-context samples, current block], zero-padding at t<0."""
    left = filter_length - 1
    indices = torch.arange(start - left, end, device=signal.device)
    valid = indices >= 0
    context = torch.zeros(indices.numel(), dtype=signal.dtype, device=signal.device)
    context[valid] = signal[indices[valid]]
    return context


def causal_convolution_block(
    source_context: torch.Tensor, rir: torch.Tensor, block_length: int
) -> torch.Tensor:
    """Compute the causal convolution outputs corresponding to the block.

    source_context must contain L-1 samples preceding the first output sample,
    followed by the current block's source samples.
    """
    rir = rir.flatten()
    source_context = source_context.flatten()
    expected = rir.numel() - 1 + block_length
    if source_context.numel() != expected:
        raise ValueError(
            f"Expected context length {expected}, got {source_context.numel()}"
        )
    # Conv1d is cross-correlation, hence reverse the causal FIR taps.
    output = F.conv1d(
        source_context.view(1, 1, -1),
        rir.flip(0).view(1, 1, -1),
    )
    return output.flatten()
