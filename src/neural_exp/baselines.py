"""Classical reference methods with documented assumptions.

The LMS desired-response construction is not fully specified in the paper and
is intentionally not implemented as a blind baseline. RemixIT and BUDDy need
their official released checkpoints and inference code; no substitute model is
silently used here.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft


def _stft(x, sample_rate=16_000, nperseg=512, hop=256):
    return stft(x, fs=sample_rate, window="hann", nperseg=nperseg,
                noverlap=nperseg-hop, nfft=512, boundary="zeros", padded=True)


def _istft(z, sample_rate=16_000, nperseg=512, hop=256, length=None):
    _, x = istft(z, fs=sample_rate, window="hann", nperseg=nperseg,
                 noverlap=nperseg-hop, nfft=512, input_onesided=True,
                 boundary=True)
    if length is not None:
        x = x[:length]
        if x.size < length:
            x = np.pad(x, (0, length-x.size))
    return x.astype(np.float32)


def spectral_subtraction(signal, sample_rate=16_000, floor=0.1, noise_fraction=0.1):
    """Simple Polack-inspired magnitude subtraction (not exact reference code)."""
    f, t, z = _stft(np.asarray(signal), sample_rate)
    magnitude, phase = np.abs(z), np.angle(z)
    energy = np.mean(magnitude ** 2, axis=0)
    count = max(1, int(np.ceil(noise_fraction * energy.size)))
    idx = np.argsort(energy)[:count]
    noise = np.mean(magnitude[:, idx], axis=1, keepdims=True)
    enhanced_mag = np.maximum(magnitude - noise, floor * magnitude)
    return _istft(enhanced_mag * np.exp(1j * phase), sample_rate, length=len(signal))


def decision_directed_wiener(signal, sample_rate=16_000, alpha=0.98, noise_fraction=0.1):
    """Decision-directed Wiener baseline with low-energy noise PSD estimate."""
    _, _, z = _stft(np.asarray(signal), sample_rate)
    power = np.abs(z) ** 2
    energy = power.mean(axis=0)
    count = max(1, int(np.ceil(noise_fraction * energy.size)))
    idx = np.argsort(energy)[:count]
    noise_psd = np.mean(power[:, idx], axis=1, keepdims=True) + 1e-10
    gamma = power / noise_psd
    priori = np.zeros_like(gamma)
    for frame in range(gamma.shape[1]):
        if frame == 0:
            priori[:, frame] = np.maximum(gamma[:, frame] - 1.0, 0.0)
        else:
            previous_clean = np.abs(z[:, frame - 1]) ** 2
            priori[:, frame] = alpha * previous_clean / noise_psd[:, 0] + (1 - alpha) * np.maximum(gamma[:, frame] - 1.0, 0.0)
    gain = priori / (1.0 + priori)
    return _istft(gain * z, sample_rate, length=len(signal))


def wpe_dereverberation(signal, sample_rate=16_000, taps=10, delay=3, iterations=3):
    """WPE adapter; requires nara_wpe. Uses the paper's taps/delay/iterations."""
    try:
        from nara_wpe.wpe import wpe
    except ImportError as exc:
        raise ImportError("WPE baseline requires `pip install nara-wpe`") from exc
    from scipy.signal import stft as scipy_stft, istft as scipy_istft
    f, t, z = scipy_stft(np.asarray(signal), fs=sample_rate, nperseg=512,
                          noverlap=384, nfft=512, boundary="zeros")
    enhanced = wpe(
        z[:, :, None], taps=taps, delay=delay, iterations=iterations, statistics_mode="full"
    )[:, :, 0]
    _, out = scipy_istft(enhanced, fs=sample_rate, nperseg=512,
                         noverlap=384, nfft=512, input_onesided=True, boundary=True)
    return out[:len(signal)].astype(np.float32)


def lms_dereverberation(*args, **kwargs):
    raise NotImplementedError(
        "LMS is intentionally disabled: the manuscript does not define the "
        "desired response, regressor, prediction delay, or output mapping."
    )


def pretrained_baseline(*args, method: str, checkpoint: str | None = None, **kwargs):
    if method.lower() not in {"remixit", "buddy"}:
        raise ValueError("method must be 'remixit' or 'buddy'")
    if not checkpoint:
        raise ValueError(f"{method} requires the official model checkpoint")
    raise NotImplementedError(
        f"{method} adapter is a placeholder until the exact official checkpoint "
        "identifier and inference repository/configuration are pinned. Do not substitute another model."
    )
