"""Typed configuration objects for Neural-Exp.

Values explicitly stated in the manuscript are represented as defaults.
Values not specified by the manuscript are labelled as implementation choices
in docs/REPRODUCIBILITY_GAPS.md and in the corresponding config comments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 16_000
    n_fft: int = 512
    win_length: int = 512  # 32 ms at 16 kHz
    hop_length: int = 256  # 50% hop
    eps: float = 1e-8


@dataclass
class RIRConfig:
    filter_lengths: list[int] = field(default_factory=lambda: [4096, 8192, 16384, 32768])
    rt60_min: float = 0.1
    rt60_max: float = 1.5
    source_distance_min: float = 1.0
    source_distance_max: float = 8.0
    absorption_min: float = 0.1
    absorption_max: float = 0.7
    image_source_order: int = 40
    fade_ms: float = 10.0
    onset_alignment: str = "preserve"  # manuscript does not confirm actual convention


@dataclass
class OptimizationConfig:
    episode_seconds: float = 0.5
    steps_per_episode: int = 15
    rho: float = 1.0
    eta: float = 5e-3
    clip_fraction: float = 0.1
    projection_eps: float = 1e-12
    rec_weight: float = 1.0
    lpc_weight: float = 0.15
    lpc_order: int = 10
    lpc_eps: float = 1e-8


@dataclass
class PolicyConfig:
    rir_pool_bins: int = 256
    encoder_hidden: int = 512
    head_hidden: int = 128
    action_bins: int = 128  # compact per-region controls; see reproducibility notes
    action_std: float = 0.01
    learning_rate: float = 2e-4
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    critic_coef: float = 0.5  # not specified in manuscript; configurable choice
    update_epochs: int = 1   # not specified in manuscript; configurable choice
    normalize_advantage: bool = False  # not specified in manuscript


@dataclass
class RewardConfig:
    alpha_srmr: float = 0.60
    beta_lpc: float = 0.15
    beta_rec: float = 0.25
    shaping_kappa: float = 0.1
    srmr_backend: str = "srmrpy"  # use "proxy" only for smoke tests
    srmr_max: float | None = None  # numerical value is not specified in the manuscript
    srmr_fast: bool = True
    srmr_normalized: bool = False
    low_energy_fraction: float = 0.10
    inverse_floor: float = 1e-6


@dataclass
class SimulationConfig:
    rooms: int = 50
    random_seeds: list[int] = field(default_factory=lambda: [42, 123, 456])
    width_range_m: tuple[float, float] = (3.0, 40.0)
    depth_range_m: tuple[float, float] = (2.5, 25.0)
    height_range_m: tuple[float, float] = (2.0, 15.0)
    max_room_attempts: int = 100
    common_full_rir_for_support_study: bool = False


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    rir: RIRConfig = field(default_factory=RIRConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    seed: int = 42
    device: str = "auto"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        def build(kind, key):
            values = raw.get(key, {}) or {}
            if kind is RIRConfig:
                for name in ("width_range_m", "depth_range_m", "height_range_m"):
                    if name in values:
                        values[name] = tuple(values[name])
            return kind(**values)

        return cls(
            audio=build(AudioConfig, "audio"),
            rir=build(RIRConfig, "rir"),
            optimization=build(OptimizationConfig, "optimization"),
            policy=build(PolicyConfig, "policy"),
            reward=build(RewardConfig, "reward"),
            simulation=build(SimulationConfig, "simulation"),
            seed=int(raw.get("seed", 42)),
            device=str(raw.get("device", "auto")),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        return cls.from_dict(raw)

    def validate(self, *, for_training: bool = False, allow_test_proxy: bool = False) -> None:
        if self.audio.sample_rate <= 0:
            raise ValueError("audio.sample_rate must be positive")
        if self.audio.n_fft < self.audio.win_length:
            raise ValueError("audio.n_fft must be >= audio.win_length")
        if not 0 < self.optimization.episode_seconds:
            raise ValueError("optimization.episode_seconds must be positive")
        if self.optimization.steps_per_episode < 1:
            raise ValueError("optimization.steps_per_episode must be >= 1")
        if self.optimization.clip_fraction <= 0:
            raise ValueError("optimization.clip_fraction must be positive")
        if self.policy.action_std <= 0:
            raise ValueError("policy.action_std must be positive")
        if self.reward.srmr_backend not in {"srmrpy", "proxy"}:
            raise ValueError("reward.srmr_backend must be 'srmrpy' or 'proxy'")
        if for_training and (self.reward.srmr_max is None or self.reward.srmr_max <= 0):
            raise ValueError(
                "reward.srmr_max must be set to the positive normalization constant "
                "used in the experiment. The manuscript does not state its value."
            )
        if self.reward.srmr_backend == "proxy" and for_training and not allow_test_proxy:
            raise ValueError(
                "The proxy reward is for software smoke tests only; it is not SRMR "
                "and must not be used for reported paper experiments."
            )
        for length in self.rir.filter_lengths:
            if length <= int(0.2 * self.audio.sample_rate):
                raise ValueError(f"RIR length {length} leaves an empty final lag region")
