"""On-policy four-head actor--critic and GAE update."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .config import PolicyConfig


class FourHeadActorCritic(nn.Module):
    """Four Gaussian policy heads plus a value network.

    To make the action dimension independent of L, each policy head predicts
    a fixed-size compact lag-control vector. It is interpolated onto that
    head's lag interval by rir.expand_region_actions(). The manuscript does
    not specify this dimensionality; see docs/REPRODUCIBILITY_GAPS.md.
    """
    def __init__(self, state_dim: int, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, cfg.encoder_hidden),
            nn.ReLU(),
            nn.LayerNorm(cfg.encoder_hidden),
            nn.Linear(cfg.encoder_hidden, cfg.encoder_hidden),
            nn.ReLU(),
            nn.LayerNorm(cfg.encoder_hidden),
        )
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(cfg.encoder_hidden, cfg.head_hidden),
                nn.ReLU(),
                nn.Linear(cfg.head_hidden, cfg.action_bins),
            )
            for _ in range(4)
        ])
        # Near-zero initial action means, as stated in the manuscript.
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.value_net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.value_net[-1].bias)
        self.register_buffer("fixed_std", torch.full((4, cfg.action_bins), cfg.action_std))

    def distribution(self, states: torch.Tensor) -> Normal:
        encoded = self.encoder(states)
        means = torch.stack([head(encoded) for head in self.heads], dim=-2)
        std = self.fixed_std.expand_as(means)
        return Normal(means, std)

    def act(self, state: torch.Tensor):
        distribution = self.distribution(state.unsqueeze(0))
        action = distribution.sample().squeeze(0)
        log_prob = distribution.log_prob(action.unsqueeze(0)).sum(dim=(-1, -2)).squeeze(0)
        entropy = distribution.entropy().sum(dim=(-1, -2)).squeeze(0)
        value = self.value_net(state.unsqueeze(0)).squeeze()
        return action, log_prob, entropy, value

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor):
        distribution = self.distribution(states)
        log_probs = distribution.log_prob(actions).sum(dim=(-1, -2))
        entropy = distribution.entropy().sum(dim=(-1, -2))
        values = self.value_net(states).squeeze(-1)
        return log_probs, entropy, values


@dataclass
class RolloutStep:
    state: torch.Tensor
    action: torch.Tensor
    reward: float
    next_state: torch.Tensor
    done: bool


class OnlineActorCritic:
    def __init__(self, state_dim: int, cfg: PolicyConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.model = FourHeadActorCritic(state_dim, cfg).to(device)
        self.actor_parameters = list(self.model.encoder.parameters()) + list(self.model.heads.parameters())
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters, lr=cfg.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.model.value_net.parameters(), lr=cfg.learning_rate)

    @torch.no_grad()
    def sample(self, state: torch.Tensor):
        return self.model.act(state)

    def _advantages(self, rollout: list[RolloutStep]):
        states = torch.stack([item.state for item in rollout]).to(self.device)
        next_states = torch.stack([item.next_state for item in rollout]).to(self.device)
        actions = torch.stack([item.action for item in rollout]).to(self.device)
        rewards = torch.as_tensor([item.reward for item in rollout], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([item.done for item in rollout], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            values = self.model.value_net(states).squeeze(-1)
            next_values = self.model.value_net(next_states).squeeze(-1)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros((), dtype=torch.float32, device=self.device)
        for index in reversed(range(len(rollout))):
            nonterminal = 1.0 - dones[index]
            delta = rewards[index] + self.cfg.gamma * next_values[index] * nonterminal - values[index]
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * nonterminal * gae
            advantages[index] = gae
        returns = advantages + values
        if self.cfg.normalize_advantage and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return states, actions, advantages.detach(), returns.detach()

    def update(self, rollout: list[RolloutStep]) -> dict[str, float]:
        if not rollout:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}
        states, actions, advantages, returns = self._advantages(rollout)
        actor_loss_value = critic_loss_value = entropy_value = 0.0
        for _ in range(max(1, self.cfg.update_epochs)):
            log_probs, entropy, values = self.model.evaluate_actions(states, actions)
            actor_loss = -(log_probs * advantages).mean() - self.cfg.entropy_coef * entropy.mean()
            critic_loss = torch.nn.functional.mse_loss(values, returns)

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor_parameters, self.cfg.max_grad_norm)
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad(set_to_none=True)
            (self.cfg.critic_coef * critic_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.value_net.parameters(), self.cfg.max_grad_norm)
            self.critic_optimizer.step()

            actor_loss_value = float(actor_loss.detach().cpu())
            critic_loss_value = float(critic_loss.detach().cpu())
            entropy_value = float(entropy.mean().detach().cpu())
        return {
            "actor_loss": actor_loss_value,
            "critic_loss": critic_loss_value,
            "entropy": entropy_value,
        }

    def state_dict(self):
        return self.model.state_dict()
