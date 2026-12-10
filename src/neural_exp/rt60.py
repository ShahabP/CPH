"""Blind RT60 initialization interface.

The manuscript cites Ratnam et al. (2003), but does not specify the exact
algorithmic settings or provide a verifiable implementation. The method below
is a transparent signal-energy decay heuristic and is NOT claimed to be an
exact implementation of that cited estimator.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def estimate_rt60_energy_decay(
    signal: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 50.0,
    hop_ms: float = 10.0,
    fallback_seconds: float = 0.5,
) -> float:
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < int(0.2 * sample_rate):
        return float(fallback_seconds)
    frame = max(8, int(round(frame_ms * sample_rate / 1000.0)))
    hop = max(1, int(round(hop_ms * sample_rate / 1000.0)))
    starts = np.arange(0, max(1, x.size - frame + 1), hop)
    energy = np.asarray([np.mean(x[s:s + frame] ** 2) for s in starts])
    energy_db = 10.0 * np.log10(np.maximum(energy, 1e-14))
    if energy_db.size < 8 or np.max(energy_db) - np.min(energy_db) < 12:
        return float(fallback_seconds)

    # Smooth the frame-energy trace and find locally prominent descending tails.
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smooth = np.convolve(energy_db, kernel, mode="same")
    peaks, _ = find_peaks(smooth, distance=max(1, int(0.15 * sample_rate / hop)))
    peaks = np.concatenate(([0], peaks, [len(smooth) - 1]))
    estimates = []
    times = starts / sample_rate
    for peak in peaks[:-1]:
        tail = np.flatnonzero((np.arange(smooth.size) >= peak) &
                              (smooth <= smooth[peak] - 5.0) &
                              (smooth >= smooth[peak] - 35.0))
        if tail.size < 5:
            continue
        t = times[tail]
        y = smooth[tail]
        slope, _ = np.polyfit(t, y, 1)
        if slope < -1e-6:
            rt60 = -60.0 / slope
            if 0.05 <= rt60 <= 3.0:
                estimates.append(rt60)
    if not estimates:
        return float(fallback_seconds)
    return float(np.median(estimates))
