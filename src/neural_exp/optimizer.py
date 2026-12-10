"""Episode-wise Neural-Exp test-time RIR optimizer."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .audio import (
    as_tensor,
    causal_convolution_block,
    estimate_clean_stft,
    extract_left_context,
    episode_ranges,
)
from .config import Config
from .features import state_features
from .metrics import normalized_srmr, srmr_score
from .objectives import lp_residual_concentration, rereverberation_loss
from .policy import OnlineActorCritic, RolloutStep
from .rir import expand_region_actions, exponential_prior, project_causal_unit_norm


@dataclass
class Candidate:
    episode: int
    iterate: int
    score: float
    rir: torch.Tensor


@dataclass
class EnhancementResult:
    enhanced: np.ndarray
    rir: np.ndarray
    rt60_estimate: float
    selected_episode: int
    selected_iterate: int
    selected_srmr: float
    real_time_factor: float
    history: list[dict[str, Any]]
    metadata: dict[str, Any]


class NeuralExpEstimator:
    """Blind per-utterance estimator implementing the manuscript workflow."""

    def __init__(self, config: Config, device: str | torch.device | None = None, *, allow_test_proxy: bool = False):
        self.config = config
        self.config.validate(for_training=True, allow_test_proxy=allow_test_proxy)
        if device is None or str(device) == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.policy: OnlineActorCritic | None = None

    def _score(self, signal: torch.Tensor) -> float:
        value = srmr_score(
            signal.detach().cpu().numpy(),
            self.config.audio.sample_rate,
            backend=self.config.reward.srmr_backend,
            fast=self.config.reward.srmr_fast,
            normalized=self.config.reward.srmr_normalized,
        )
        return normalized_srmr(value, float(self.config.reward.srmr_max))

    def _full_clean(self, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return estimate_clean_stft(y, h, self.config.audio, self.config.reward)

    def enhance(self, observed: np.ndarray, rt60_estimate: float | None = None) -> EnhancementResult:
        started = time.perf_counter()
        y_np = np.asarray(observed, dtype=np.float32).reshape(-1)
        if y_np.size == 0:
            raise ValueError("Observed waveform is empty")
        y = as_tensor(y_np, self.device)
        cfg = self.config
        fs = cfg.audio.sample_rate
        rir_length = cfg.rir.filter_lengths[0]

        # Initialization uses only the reverberant observation.
        if rt60_estimate is None:
            from .rt60 import estimate_rt60_energy_decay
            rt60_estimate = estimate_rt60_energy_decay(y_np, fs)
        rt60_estimate = float(np.clip(rt60_estimate, cfg.rir.rt60_min, cfg.rir.rt60_max))
        h = exponential_prior(rir_length, rt60_estimate, fs, device=self.device)

        # Fixed-size actor input: RIR pooled bins + 2 x (NFFT/2+1) statistics.
        feature_dim = cfg.policy.rir_pool_bins + 2 * (cfg.audio.n_fft // 2 + 1)
        self.policy = OnlineActorCritic(feature_dim, cfg.policy, self.device)
        ranges = list(episode_ranges(y.numel(), fs, cfg.optimization.episode_seconds))
        candidates: list[Candidate] = []
        history: list[dict[str, Any]] = []
        total_steps = cfg.optimization.steps_per_episode

        for episode_index, (start, end) in enumerate(ranges):
            y_block = y[start:end]
            rollout: list[RolloutStep] = []
            x_previous = self._full_clean(y, h).detach()
            srmr_previous = self._score(x_previous[start:end])
            lpc_previous = float(
                lp_residual_concentration(
                    x_previous[start:end], cfg.optimization.lpc_order, cfg.optimization.lpc_eps
                ).detach().cpu()
            )
            rec_previous = float(
                rereverberation_loss(y_block, x_previous, h, start, end).detach().cpu()
            )

            # The initial prior is a selectable iterate only once per utterance.
            if episode_index == 0:
                candidates.append(Candidate(episode_index + 1, 1, srmr_previous, h.detach().clone()))

            for step_index in range(total_steps):
                state = state_features(h, y_block, cfg.audio, cfg.policy)
                if cfg.optimization.rho != 0:
                    action_compact, old_log_prob, _, _ = self.policy.sample(state)
                    action = expand_region_actions(action_compact, h.numel(), fs)
                else:
                    action_compact = torch.zeros(
                        (4, cfg.policy.action_bins), dtype=h.dtype, device=self.device
                    )
                    old_log_prob = torch.zeros((), dtype=h.dtype, device=self.device)
                    action = torch.zeros_like(h)

                # Differentiate the declared TTO objective w.r.t. the current RIR.
                h_variable = h.detach().clone().requires_grad_(cfg.optimization.eta != 0)
                x_for_gradient = self._full_clean(y, h_variable)
                rec_for_gradient = rereverberation_loss(
                    y_block, x_previous.detach(), h_variable, start, end
                )
                objective = (
                    cfg.optimization.rec_weight * rec_for_gradient
                    - cfg.optimization.lpc_weight * lp_residual_concentration(
                        x_for_gradient[start:end],
                        cfg.optimization.lpc_order,
                        cfg.optimization.lpc_eps,
                    )
                )
                gradient = torch.zeros_like(h)
                if cfg.optimization.eta != 0:
                    gradient = torch.autograd.grad(objective, h_variable, allow_unused=False)[0]
                    gradient = torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)

                with torch.no_grad():
                    threshold = cfg.optimization.clip_fraction * torch.max(torch.abs(h))
                    clipped_action = torch.clamp(action, -threshold, threshold)
                    h_proposed = (
                        h
                        + cfg.optimization.rho * clipped_action
                        - cfg.optimization.eta * gradient
                    )
                    h_next = project_causal_unit_norm(
                        h_proposed, fallback=h, eps=cfg.optimization.projection_eps
                    )
                    x_next = self._full_clean(y, h_next).detach()

                srmr_next = self._score(x_next[start:end])
                lpc_next = float(
                    lp_residual_concentration(
                        x_next[start:end], cfg.optimization.lpc_order, cfg.optimization.lpc_eps
                    ).detach().cpu()
                )
                rec_next = float(
                    rereverberation_loss(y_block, x_previous, h_next, start, end).detach().cpu()
                )

                reward = (
                    cfg.reward.alpha_srmr * (srmr_next - srmr_previous)
                    + cfg.reward.beta_lpc * (lpc_next - lpc_previous)
                    - cfg.reward.beta_rec * (rec_next - rec_previous)
                )
                shaped_reward = reward + cfg.reward.shaping_kappa * (
                    cfg.policy.gamma * srmr_next - srmr_previous
                )

                # Candidate selection uses normalized episode-local SRMR.
                candidates.append(
                    Candidate(episode_index + 1, step_index + 2, srmr_next, h_next.detach().clone())
                )
                history.append({
                    "episode": episode_index + 1,
                    "step": step_index + 1,
                    "srmr_normalized": srmr_next,
                    "lpc_concentration": lpc_next,
                    "rereverberation_loss": rec_next,
                    "reward": float(reward),
                    "shaped_reward": float(shaped_reward),
                    "filter_norm": float(torch.linalg.vector_norm(h_next).cpu()),
                    "gradient_norm": float(torch.linalg.vector_norm(gradient).cpu()),
                })

                next_state = state_features(h_next, y_block, cfg.audio, cfg.policy)
                if cfg.optimization.rho != 0:
                    is_terminal = episode_index == len(ranges) - 1 and step_index == total_steps - 1
                    rollout.append(RolloutStep(
                        state=state.detach(),
                        action=action_compact.detach(),
                        reward=float(shaped_reward),
                        next_state=next_state.detach(),
                        done=is_terminal,
                    ))

                # Carry the updated source estimate into the next transition.
                h = h_next.detach()
                x_previous = x_next
                srmr_previous = srmr_next
                lpc_previous = lpc_next
                rec_previous = rec_next

            if cfg.optimization.rho != 0:
                update_stats = self.policy.update(rollout)
            else:
                update_stats = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
            history.append({"episode": episode_index + 1, "policy_update": update_stats})

        # Global selection is intentionally NOT used: the paper selects the best
        # normalized SRMR over episode-local blocks, then filters the full signal.
        selected = max(candidates, key=lambda item: item.score)
        h_star = selected.rir.to(self.device)
        x_star = self._full_clean(y, h_star).detach().cpu().numpy().astype(np.float32)
        elapsed = time.perf_counter() - started
        rtf = elapsed / max(y_np.size / fs, 1e-12)
        return EnhancementResult(
            enhanced=x_star,
            rir=h_star.detach().cpu().numpy().astype(np.float32),
            rt60_estimate=rt60_estimate,
            selected_episode=selected.episode,
            selected_iterate=selected.iterate,
            selected_srmr=selected.score,
            real_time_factor=float(rtf),
            history=history,
            metadata={
                "sample_rate": fs,
                "filter_length": rir_length,
                "episodes": len(ranges),
                "steps_per_episode": total_steps,
                "srmr_backend": cfg.reward.srmr_backend,
                "candidate_selection": "maximum normalized episode-local SRMR",
                "device": str(self.device),
                "rho": cfg.optimization.rho,
                "eta": cfg.optimization.eta,
                "warning": "Reference implementation includes documented choices for underspecified manuscript details.",
            },
        )
