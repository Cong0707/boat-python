from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.distributions import Categorical


HiddenState = Tuple[torch.Tensor, torch.Tensor]


class BoatPolicy(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        state_dim: int,
        action_dim: int = 9,
        hidden_size: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim

        self.grid_encoder = nn.Sequential(
            nn.Conv2d(grid_channels, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.lstm = nn.LSTM(input_size=128, hidden_size=hidden_size, num_layers=1)
        self.actor = nn.Linear(hidden_size, action_dim)
        self.critic = nn.Linear(hidden_size, 1)

    def prepare_for_device(self) -> None:
        # Let cuDNN reuse a packed layout for the recurrent weights after device moves / checkpoint loads.
        self.lstm.flatten_parameters()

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
        output, hidden = self.lstm(features.unsqueeze(0), hidden)
        latent = output.squeeze(0)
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
        output, hidden = self.lstm(features.unsqueeze(0), hidden)
        values = self.critic(output.squeeze(0)).squeeze(-1)
        return values, hidden

    def evaluate_sequence(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        hidden: HiddenState,
        episode_starts: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        time_steps = state.shape[0]
        batch_size = state.shape[1]
        features = self.encode_batch(grid, state)
        value_steps = features.new_empty((time_steps, batch_size))
        entropy_steps = features.new_empty((time_steps, batch_size))
        logprob_steps = features.new_empty((time_steps, batch_size))
        hidden = (hidden[0].clone(), hidden[1].clone())
        reset_flags = episode_starts.any(dim=1).tolist()
        segment_start = 0
        while segment_start < time_steps:
            hidden = self.mask_hidden(hidden, episode_starts[segment_start])
            segment_end = segment_start + 1
            while segment_end < time_steps and not reset_flags[segment_end]:
                segment_end += 1

            output, hidden = self.lstm(features[segment_start:segment_end], hidden)
            latent = output.reshape(-1, output.shape[-1])
            logits = self.actor(latent).reshape(segment_end - segment_start, batch_size, self.action_dim)
            values = self.critic(latent).squeeze(-1).reshape(segment_end - segment_start, batch_size)
            dist = Categorical(logits=logits)
            value_steps[segment_start:segment_end] = values
            entropy_steps[segment_start:segment_end] = dist.entropy()
            logprob_steps[segment_start:segment_end] = dist.log_prob(actions[segment_start:segment_end])
            segment_start = segment_end

        return logprob_steps, value_steps, entropy_steps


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
        output, hidden = self.policy.lstm(features.unsqueeze(0), hidden)
        latent = output.squeeze(0)
        logits = self.policy.actor(latent)
        values = self.policy.critic(latent).squeeze(-1)
        return logits, values, hidden[0], hidden[1]
