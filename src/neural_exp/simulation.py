"""Image-source room generation and reverberant observation synthesis."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import fftconvolve

from .config import Config
from .rir import truncate_with_half_hann, rir_peak_and_geometric_delay


@dataclass
class RoomRecord:
    room_id: str
    seed: int
    width_m: float
    depth_m: float
    height_m: float
    absorption: float
    source_xyz: list[float]
    microphone_xyz: list[float]
    source_receiver_distance_m: float
    measured_rt60_s: float
    rir_peak_index: int
    geometric_delay_index: int
    peak_minus_geometric_samples: int

    def to_dict(self):
        return asdict(self)


def schroeder_rt60(rir: np.ndarray, sample_rate: int) -> float:
    """Estimate a Schroeder T30 from an RIR; return NaN when fit is unstable."""
    h = np.asarray(rir, dtype=np.float64).reshape(-1)
    if h.size < 32 or np.sum(h * h) <= 1e-20:
        return float("nan")
    decay = np.cumsum((h[::-1] ** 2))[::-1]
    decay /= max(float(decay[0]), 1e-20)
    db = 10.0 * np.log10(np.maximum(decay, 1e-14))
    # Avoid initial direct-sound region: fit -5 to -35 dB as a T30 proxy.
    indices = np.flatnonzero((db <= -5.0) & (db >= -35.0))
    if indices.size < 20:
        return float("nan")
    times = indices / sample_rate
    slope, _ = np.polyfit(times, db[indices], 1)
    if slope >= 0:
        return float("nan")
    return float(-60.0 / slope)


def _sample_source_mic(dimensions: np.ndarray, rng: np.random.Generator, min_distance: float, max_distance: float):
    margin = np.minimum(0.5, dimensions * 0.15)
    low, high = margin, dimensions - margin
    for _ in range(5000):
        source = rng.uniform(low, high)
        mic = rng.uniform(low, high)
        distance = float(np.linalg.norm(source - mic))
        if min_distance <= distance <= max_distance:
            return source, mic, distance
    raise RuntimeError("Could not sample a valid source/microphone pair for this room")


def generate_room_rir(
    config: Config,
    room_index: int,
    seed: int,
    max_length: int | None = None,
) -> tuple[np.ndarray, RoomRecord]:
    """Generate one shoebox RIR with pyroomacoustics.

    Room dimensions and absorption are sampled within the manuscript ranges.
    Exact dimension distributions and room-class construction are not given in
    the manuscript, so the generator uses independent uniform draws and saves
    every realized value to metadata.
    """
    try:
        import pyroomacoustics as pra
    except ImportError as exc:
        raise ImportError("Room simulation requires `pip install pyroomacoustics`") from exc

    cfg = config
    sim = cfg.simulation
    rng = np.random.default_rng(seed)
    if hasattr(pra, "random") and hasattr(pra.random, "seed"):
        pra.random.seed(int(seed))
    accepted = None
    last_rt60 = float("nan")
    for attempt in range(max(1, sim.max_room_attempts)):
        dimensions = np.array([
            rng.uniform(*sim.width_range_m),
            rng.uniform(*sim.depth_range_m),
            rng.uniform(*sim.height_range_m),
        ], dtype=float)
        absorption = float(rng.uniform(cfg.rir.absorption_min, cfg.rir.absorption_max))
        try:
            source, mic, distance = _sample_source_mic(
                dimensions, rng, cfg.rir.source_distance_min, cfg.rir.source_distance_max
            )
        except RuntimeError:
            continue
        room = pra.ShoeBox(
            dimensions.tolist(),
            fs=cfg.audio.sample_rate,
            materials=pra.Material(energy_absorption=absorption),
            max_order=cfg.rir.image_source_order,
        )
        room.add_source(source.tolist())
        room.add_microphone_array(mic.reshape(3, 1))
        room.compute_rir()
        raw_rir = np.asarray(room.rir[0][0], dtype=np.float32)
        measured_rt60 = schroeder_rt60(raw_rir, cfg.audio.sample_rate)
        last_rt60 = measured_rt60
        if not np.isfinite(measured_rt60):
            continue
        if not cfg.rir.rt60_min <= measured_rt60 <= cfg.rir.rt60_max:
            continue
        accepted = (dimensions, absorption, source, mic, distance, raw_rir, measured_rt60)
        break
    if accepted is None:
        raise RuntimeError(
            f"Could not draw a room with measured T60 in "
            f"[{cfg.rir.rt60_min}, {cfg.rir.rt60_max}] s after "
            f"{sim.max_room_attempts} attempts (last estimate: {last_rt60}). "
            "Increase simulation.max_room_attempts or review the room ranges."
        )
    dimensions, absorption, source, mic, distance, raw_rir, measured_rt60 = accepted
    if max_length is None:
        max_length = max(cfg.rir.filter_lengths)
    rir = truncate_with_half_hann(raw_rir, max_length, cfg.rir.fade_ms, cfg.audio.sample_rate)
    delay = rir_peak_and_geometric_delay(rir, distance, cfg.audio.sample_rate)
    record = RoomRecord(
        room_id=f"room_{room_index:03d}_seed_{seed}",
        seed=int(seed),
        width_m=float(dimensions[0]),
        depth_m=float(dimensions[1]),
        height_m=float(dimensions[2]),
        absorption=absorption,
        source_xyz=source.tolist(),
        microphone_xyz=mic.tolist(),
        source_receiver_distance_m=distance,
        measured_rt60_s=measured_rt60,
        rir_peak_index=delay["peak_index"],
        geometric_delay_index=delay["geometric_index"],
        peak_minus_geometric_samples=delay["peak_minus_geometric_samples"],
    )
    if cfg.rir.onset_alignment == "align_peak":
        # This is an explicit alternative mode, not the default reported method.
        peak = delay["peak_index"]
        if peak > 0:
            rir = np.concatenate([rir[peak:], np.zeros(peak, dtype=np.float32)])[:max_length]
    elif cfg.rir.onset_alignment != "preserve":
        raise ValueError("rir.onset_alignment must be 'preserve' or 'align_peak'")
    return rir, record


def simulate_reverberant(clean: np.ndarray, rir: np.ndarray, noise_snr_db: float | None = None, seed: int = 0):
    """Causal convolution, cropped to the clean utterance length, optional AWGN."""
    x = np.asarray(clean, dtype=np.float32).reshape(-1)
    h = np.asarray(rir, dtype=np.float32).reshape(-1)
    y = fftconvolve(x, h, mode="full")[:x.size].astype(np.float32)
    if noise_snr_db is not None:
        rng = np.random.default_rng(seed)
        signal_power = float(np.mean(y ** 2))
        noise_power = signal_power / (10.0 ** (float(noise_snr_db) / 10.0))
        y += rng.normal(0.0, np.sqrt(noise_power), size=y.size).astype(np.float32)
    return y
