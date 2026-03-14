from __future__ import annotations

from typing import Any, Mapping, Tuple

import torch
from torch import nn
from torch.distributions import Categorical


HiddenState = Tuple[torch.Tensor, torch.Tensor]

LEGACY_MODEL_CONFIG = {
    "hidden_size": 128,
    "encoder_dim": 64,
}

DEFAULT_MODEL_CONFIG = {
    "hidden_size": 192,
    "encoder_dim": 96,
}


def resolve_model_config(
    raw_config: Mapping[str, Any] | None = None,
    *,
    default_hidden_size: int = DEFAULT_MODEL_CONFIG["hidden_size"],
    default_encoder_dim: int = DEFAULT_MODEL_CONFIG["encoder_dim"],
) -> dict[str, int]:
    hidden_size = default_hidden_size
    encoder_dim = default_encoder_dim
    if raw_config is not None:
        if raw_config.get("hidden_size") is not None:
            hidden_size = int(raw_config["hidden_size"])
        if raw_config.get("encoder_dim") is not None:
            encoder_dim = int(raw_config["encoder_dim"])
    return {
        "hidden_size": max(64, hidden_size),
        "encoder_dim": max(32, encoder_dim),
    }


def checkpoint_model_config(schema: Mapping[str, Any] | None) -> dict[str, int]:
    raw_model_config = None if schema is None else schema.get("model_config")
    return resolve_model_config(
        raw_model_config if isinstance(raw_model_config, Mapping) else None,
        default_hidden_size=LEGACY_MODEL_CONFIG["hidden_size"],
        default_encoder_dim=LEGACY_MODEL_CONFIG["encoder_dim"],
    )


class BoatPolicy(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        state_dim: int,
        action_dim: int = 9,
        hidden_size: int = DEFAULT_MODEL_CONFIG["hidden_size"],
        encoder_dim: int = DEFAULT_MODEL_CONFIG["encoder_dim"],
    ) -> None:
        super().__init__()
        resolved = resolve_model_config(
            {
                "hidden_size": hidden_size,
                "encoder_dim": encoder_dim,
            }
        )
        self.hidden_size = resolved["hidden_size"]
        self.encoder_dim = resolved["encoder_dim"]
        self.action_dim = action_dim
        self.grid_base_channels = max(16, self.encoder_dim // 4)
        self.fusion_dim = self.encoder_dim * 2

        self.grid_encoder = nn.Sequential(
            nn.Conv2d(grid_channels, self.grid_base_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.grid_base_channels, self.grid_base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.grid_base_channels * 2, self.grid_base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.grid_base_channels * 4, self.encoder_dim),
            nn.Tanh(),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, self.encoder_dim),
            nn.Tanh(),
            nn.Linear(self.encoder_dim, self.encoder_dim),
            nn.Tanh(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(self.encoder_dim * 2, self.fusion_dim),
            nn.Tanh(),
            nn.Linear(self.fusion_dim, self.fusion_dim),
            nn.Tanh(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(self.fusion_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
        )
        self.actor = nn.Linear(self.hidden_size, action_dim)
        self.critic = nn.Linear(self.hidden_size, 1)

    def export_config(self) -> dict[str, int]:
        return {
            "hidden_size": self.hidden_size,
            "encoder_dim": self.encoder_dim,
        }

    def prepare_for_device(self) -> None:
        return

    def initial_state(self, batch_size: int, device: torch.device) -> HiddenState:
        h = torch.zeros(1, batch_size, self.hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return h, c

    @staticmethod
    def mask_hidden(hidden: HiddenState, episode_start: torch.Tensor | None) -> HiddenState:
        if episode_start is None:
            return hidden
        mask = (~episode_start.bool()).float().view(1, -1, 1)
        return hidden[0] * mask, hidden[1] * mask

    def encode_batch(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        leading_shape = state.shape[:-1]
        grid_flat = grid.reshape(-1, *grid.shape[-3:])
        state_flat = state.reshape(-1, state.shape[-1])
        grid_features = self.grid_encoder(grid_flat)
        state_features = self.state_encoder(state_flat)
        fused = self.fusion(torch.cat((grid_features, state_features), dim=-1))
        return fused.reshape(*leading_shape, -1)

    def encode(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.encode_batch(grid, state)

    def act(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        hidden: HiddenState,
        episode_start: torch.Tensor | None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, HiddenState]:
        hidden = self.mask_hidden(hidden, episode_start)
        features = self.encode_batch(grid, state)
        latent = self.policy_head(features)
        logits = self.actor(latent)
        values = self.critic(latent).squeeze(-1)
        dist = Categorical(logits=logits)
        actions = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        logprob = dist.log_prob(actions)
        entropy = dist.entropy()
        return actions, logprob, values, entropy, hidden

    def value_only(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        hidden: HiddenState,
        episode_start: torch.Tensor | None,
    ) -> tuple[torch.Tensor, HiddenState]:
        hidden = self.mask_hidden(hidden, episode_start)
        features = self.encode_batch(grid, state)
        latent = self.policy_head(features)
        values = self.critic(latent).squeeze(-1)
        return values, hidden

    def evaluate_sequence(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        hidden: HiddenState,
        episode_starts: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.encode_batch(grid, state)
        latent = self.policy_head(features.reshape(-1, features.shape[-1]))
        logits = self.actor(latent).reshape(*features.shape[:-1], self.action_dim)
        values = self.critic(latent).squeeze(-1).reshape(*features.shape[:-1])
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), values, dist.entropy()

    def evaluate_actions(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.encode_batch(grid, state)
        latent = self.policy_head(features)
        logits = self.actor(latent)
        values = self.critic(latent).squeeze(-1)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), values, dist.entropy()


class BoatInferenceWrapper(nn.Module):
    def __init__(self, policy: BoatPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        hidden_h: torch.Tensor,
        hidden_c: torch.Tensor,
        episode_start: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = (hidden_h, hidden_c)
        hidden = self.policy.mask_hidden(hidden, episode_start > 0.5)
        features = self.policy.encode_batch(grid, state)
        latent = self.policy.policy_head(features)
        logits = self.policy.actor(latent)
        values = self.policy.critic(latent).squeeze(-1)
        return logits, values, hidden[0], hidden[1]
