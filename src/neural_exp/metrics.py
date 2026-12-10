"""Non-intrusive optimization scores and evaluation-only intrusive metrics."""
from __future__ import annotations

import numpy as np


def srmr_score(signal: np.ndarray, sample_rate: int, backend: str = "srmrpy", fast: bool = True, normalized: bool = False) -> float:
    """Compute SRMR using SRMRpy, or an explicitly non-paper smoke-test proxy."""
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if x.size < int(0.1 * sample_rate):
        return 0.0
    if backend == "proxy":
        # Software-only smoke-test proxy. This is NOT SRMR and must not be
        # used for the manuscript's reported experiments.
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        roughness = float(np.mean(np.abs(np.diff(x))) + 1e-12)
        return rms / (rms + roughness)
    if backend != "srmrpy":
        raise ValueError(f"Unknown SRMR backend: {backend}")
    try:
        from srmrpy import srmr
    except ImportError as exc:
        raise ImportError(
            "SRMRpy is required for paper-faithful reward computation. Install it "
            "with `pip install git+https://github.com/jfsantos/SRMRpy`."
        ) from exc
    value = srmr(
        x.astype(np.float64),
        int(sample_rate),
        fast=bool(fast),
        norm=bool(normalized),
    )
    # SRMRpy versions may return a scalar or a tuple; normalize both forms.
    if isinstance(value, tuple):
        value = value[0]
    value = float(np.asarray(value).squeeze())
    if not np.isfinite(value):
        return 0.0
    return value


def normalized_srmr(value: float, srmr_max: float) -> float:
    if srmr_max <= 0:
        raise ValueError("srmr_max must be positive")
    return float(min(max(value / srmr_max, 0.0), 1.0))


def drr_from_rir(rir: np.ndarray, sample_rate: int, half_window_ms: float = 2.5) -> float:
    """Compute DRR using a symmetric window around the principal RIR peak."""
    h = np.asarray(rir, dtype=np.float64).reshape(-1)
    if h.size == 0:
        return float("nan")
    peak = int(np.argmax(np.abs(h)))
    radius = max(0, int(round(half_window_ms * sample_rate / 1000.0)))
    start, end = max(0, peak - radius), min(h.size, peak + radius + 1)
    direct = float(np.sum(h[start:end] ** 2))
    reverberant = float(np.sum(np.concatenate([h[:start], h[end:]]) ** 2))
    return float(10.0 * np.log10((direct + 1e-20) / (reverberant + 1e-20)))


def normalized_projection_misalignment(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Scale-adjusted RIR error as in manuscript Eq. (NPM)."""
    h = np.asarray(reference, dtype=np.float64).reshape(-1)
    g = np.asarray(estimate, dtype=np.float64).reshape(-1)
    n = max(h.size, g.size)
    h_pad = np.zeros(n, dtype=np.float64); h_pad[:h.size] = h
    g_pad = np.zeros(n, dtype=np.float64); g_pad[:g.size] = g
    denominator = float(np.dot(g_pad, g_pad))
    if denominator <= 1e-20:
        return 0.0 if np.linalg.norm(h_pad) <= 1e-20 else float("inf")
    scale = float(np.dot(h_pad, g_pad) / denominator)
    relative = np.linalg.norm(h_pad - scale * g_pad) / max(np.linalg.norm(h_pad), 1e-20)
    return float(20.0 * np.log10(max(relative, 1e-20)))


def fit_effective_response(clean: np.ndarray, enhanced: np.ndarray, length: int) -> np.ndarray:
    """Fit a causal effective response by matrix-free least squares.

    This clean-reference-based utility is for evaluation only. A matrix-free
    LinearOperator avoids allocating the dense N-by-L Toeplitz matrix, which
    becomes prohibitive for the filter lengths in this manuscript.
    """
    from scipy.signal import correlate, fftconvolve
    from scipy.sparse.linalg import LinearOperator, lsqr

    x = np.asarray(clean, dtype=np.float64).reshape(-1)
    y = np.asarray(enhanced, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if length <= 0 or n <= 1:
        raise ValueError("Effective-response length and signal duration must be positive")
    support = min(int(length), n)

    def matvec(coeff):
        return fftconvolve(x, coeff, mode="full")[:n]

    def rmatvec(residual):
        corr = correlate(residual, x, mode="full", method="fft")
        return corr[n - 1 : n - 1 + support]

    operator = LinearOperator((n, support), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    max_iterations = min(500, max(80, 2 * int(np.sqrt(support))))
    coeff = lsqr(operator, y, atol=1e-6, btol=1e-6, iter_lim=max_iterations)[0]
    if support < length:
        coeff = np.pad(coeff, (0, length - support))
    return coeff.astype(np.float32)


def output_only_effective_drr(
    clean: np.ndarray, enhanced: np.ndarray, response_length: int, sample_rate: int
) -> tuple[float, np.ndarray]:
    """Return the clean-reference-fitted effective-response DRR surrogate.

    This is evaluation-only and must never be used inside the optimizer. The
    response length is an explicit caller choice because the manuscript does
    not specify the least-squares fit support for each output-only baseline.
    """
    response = fit_effective_response(clean, enhanced, response_length)
    return drr_from_rir(response, sample_rate), response

def intrusive_speech_metrics(clean: np.ndarray, enhanced: np.ndarray, sample_rate: int) -> dict[str, float]:
    """PESQ/STOI are optional evaluation-only dependencies."""
    clean = np.asarray(clean, dtype=np.float32).reshape(-1)
    enhanced = np.asarray(enhanced, dtype=np.float32).reshape(-1)
    n = min(clean.size, enhanced.size)
    result: dict[str, float] = {}
    try:
        from pesq import pesq
        mode = "wb" if sample_rate == 16_000 else "nb"
        result["pesq"] = float(pesq(sample_rate, clean[:n], enhanced[:n], mode))
    except ImportError:
        result["pesq"] = float("nan")
    try:
        from pystoi import stoi
        result["stoi"] = float(stoi(clean[:n], enhanced[:n], sample_rate, extended=False))
    except ImportError:
        result["stoi"] = float("nan")
    return result


def compute_evaluation_metrics(
    clean: np.ndarray,
    enhanced: np.ndarray,
    estimated_rir: np.ndarray,
    true_rir: np.ndarray | None,
    sample_rate: int,
) -> dict[str, float]:
    metrics = intrusive_speech_metrics(clean, enhanced, sample_rate)
    if true_rir is not None:
        metrics["drr"] = drr_from_rir(estimated_rir, sample_rate)
        metrics["npm"] = normalized_projection_misalignment(true_rir, estimated_rir)
    metrics["drr_effective_surrogate"] = float("nan")
    return metrics
