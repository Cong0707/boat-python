from __future__ import annotations

from typing import Any, Mapping, Tuple

import torch
from torch import nn
from torch.distributions import Categorical


HiddenState = Tuple[torch.Tensor, torch.Tensor]

LEGACY_MODEL_CONFIG = {
    "hidden_size": 128,
    "encoder_dim": 64,
    "architecture": "conv_v1",
    "transformer_layers": 0,
    "transformer_heads": 0,
}

DEFAULT_MODEL_CONFIG = {
    "hidden_size": 192,
    "encoder_dim": 96,
    "architecture": "hybrid_v3",
    "transformer_layers": 2,
    "transformer_heads": 4,
}


def _group_norm_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


def _resolve_transformer_heads(encoder_dim: int, requested_heads: int) -> int:
    heads = max(1, int(requested_heads))
    while heads > 1 and encoder_dim % heads != 0:
        heads -= 1
    return max(1, heads)


def resolve_model_config(
    raw_config: Mapping[str, Any] | None = None,
    *,
    default_hidden_size: int = DEFAULT_MODEL_CONFIG["hidden_size"],
    default_encoder_dim: int = DEFAULT_MODEL_CONFIG["encoder_dim"],
    default_architecture: str = DEFAULT_MODEL_CONFIG["architecture"],
    default_transformer_layers: int = DEFAULT_MODEL_CONFIG["transformer_layers"],
    default_transformer_heads: int = DEFAULT_MODEL_CONFIG["transformer_heads"],
) -> dict[str, Any]:
    hidden_size = default_hidden_size
    encoder_dim = default_encoder_dim
    architecture = default_architecture
    transformer_layers = default_transformer_layers
    transformer_heads = default_transformer_heads
    if raw_config is not None:
        if raw_config.get("hidden_size") is not None:
            hidden_size = int(raw_config["hidden_size"])
        if raw_config.get("encoder_dim") is not None:
            encoder_dim = int(raw_config["encoder_dim"])
        if raw_config.get("architecture") is not None:
            architecture = str(raw_config["architecture"])
        if raw_config.get("transformer_layers") is not None:
            transformer_layers = int(raw_config["transformer_layers"])
        if raw_config.get("transformer_heads") is not None:
            transformer_heads = int(raw_config["transformer_heads"])

    architecture = architecture if architecture in {"conv_v1", "hybrid_v2", "hybrid_v3"} else default_architecture
    hidden_size = max(64, int(hidden_size))
    encoder_dim = max(32, int(encoder_dim))
    if architecture == "conv_v1":
        transformer_layers = 0
        transformer_heads = 0
    else:
        transformer_layers = max(1, int(transformer_layers))
        transformer_heads = _resolve_transformer_heads(encoder_dim, transformer_heads)
    return {
        "hidden_size": hidden_size,
        "encoder_dim": encoder_dim,
        "architecture": architecture,
        "transformer_layers": transformer_layers,
        "transformer_heads": transformer_heads,
    }


def checkpoint_model_config(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    raw_model_config = None if schema is None else schema.get("model_config")
    return resolve_model_config(
        raw_model_config if isinstance(raw_model_config, Mapping) else None,
        default_hidden_size=LEGACY_MODEL_CONFIG["hidden_size"],
        default_encoder_dim=LEGACY_MODEL_CONFIG["encoder_dim"],
        default_architecture=LEGACY_MODEL_CONFIG["architecture"],
        default_transformer_layers=LEGACY_MODEL_CONFIG["transformer_layers"],
        default_transformer_heads=LEGACY_MODEL_CONFIG["transformer_heads"],
    )


class DepthwiseResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_norm_groups(channels)
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.dw_norm = nn.GroupNorm(groups, channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.pw_norm = nn.GroupNorm(groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = self.dw_norm(x)
        x = self.act(x)
        x = self.pw(x)
        x = self.pw_norm(x)
        return residual + self.act(x)


class TokenMixingBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = _resolve_transformer_heads(dim, heads)
        self.head_dim = dim // self.heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        batch_size, token_count, channels = q.shape
        q = q.reshape(batch_size, token_count, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, token_count, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, token_count, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        x = torch.matmul(attn, v)
        x = x.transpose(1, 2).reshape(batch_size, token_count, channels)
        x = residual + self.proj(x)
        x = x + self.mlp(self.norm2(x))
        return x


class HybridGridEncoder(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        encoder_dim: int,
        *,
        transformer_layers: int,
        transformer_heads: int,
    ) -> None:
        super().__init__()
        stem_dim = max(32, encoder_dim // 2)
        self.stem = nn.Sequential(
            nn.Conv2d(grid_channels, stem_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_norm_groups(stem_dim), stem_dim),
            nn.GELU(),
            nn.Conv2d(stem_dim, encoder_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_norm_groups(encoder_dim), encoder_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DepthwiseResidualBlock(encoder_dim),
            DepthwiseResidualBlock(encoder_dim),
        )
        self.token_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.position_embedding = nn.Parameter(torch.zeros(1, 16, encoder_dim))
        self.token_mixer = nn.ModuleList(
            [TokenMixingBlock(encoder_dim, transformer_heads) for _ in range(max(1, transformer_layers))]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(encoder_dim * 2),
            nn.Linear(encoder_dim * 2, encoder_dim),
            nn.GELU(),
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        x = self.stem(grid)
        x = self.blocks(x)
        x = self.token_pool(x)
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self.position_embedding
        for block in self.token_mixer:
            tokens = block(tokens)
        pooled = torch.cat((tokens.mean(dim=1), tokens.amax(dim=1)), dim=-1)
        return self.output(pooled)


class HiresHybridGridEncoder(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        encoder_dim: int,
        *,
        transformer_layers: int,
        transformer_heads: int,
    ) -> None:
        super().__init__()
        stem_dim = max(32, encoder_dim // 2)
        mid_dim = max(48, (stem_dim + encoder_dim) // 2)
        self.stem = nn.Sequential(
            nn.Conv2d(grid_channels, stem_dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(_group_norm_groups(stem_dim), stem_dim),
            nn.GELU(),
            DepthwiseResidualBlock(stem_dim),
            nn.Conv2d(stem_dim, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_norm_groups(mid_dim), mid_dim),
            nn.GELU(),
            DepthwiseResidualBlock(mid_dim),
            nn.Conv2d(mid_dim, encoder_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_norm_groups(encoder_dim), encoder_dim),
            nn.GELU(),
            DepthwiseResidualBlock(encoder_dim),
            DepthwiseResidualBlock(encoder_dim),
        )
        self.token_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.position_embedding = nn.Parameter(torch.zeros(1, 16, encoder_dim))
        self.token_mixer = nn.ModuleList(
            [TokenMixingBlock(encoder_dim, transformer_heads) for _ in range(max(1, transformer_layers))]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(encoder_dim * 2),
            nn.Linear(encoder_dim * 2, encoder_dim),
            nn.GELU(),
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        x = self.stem(grid)
        x = self.token_pool(x)
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self.position_embedding
        for block in self.token_mixer:
            tokens = block(tokens)
        pooled = torch.cat((tokens.mean(dim=1), tokens.amax(dim=1)), dim=-1)
        return self.output(pooled)


class BoatPolicy(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        state_dim: int,
        action_dim: int = 9,
        hidden_size: int = DEFAULT_MODEL_CONFIG["hidden_size"],
        encoder_dim: int = DEFAULT_MODEL_CONFIG["encoder_dim"],
        architecture: str = DEFAULT_MODEL_CONFIG["architecture"],
        transformer_layers: int = DEFAULT_MODEL_CONFIG["transformer_layers"],
        transformer_heads: int = DEFAULT_MODEL_CONFIG["transformer_heads"],
    ) -> None:
        super().__init__()
        resolved = resolve_model_config(
            {
                "hidden_size": hidden_size,
                "encoder_dim": encoder_dim,
                "architecture": architecture,
                "transformer_layers": transformer_layers,
                "transformer_heads": transformer_heads,
            }
        )
        self.hidden_size = int(resolved["hidden_size"])
        self.encoder_dim = int(resolved["encoder_dim"])
        self.architecture = str(resolved["architecture"])
        self.transformer_layers = int(resolved["transformer_layers"])
        self.transformer_heads = int(resolved["transformer_heads"])
        self.action_dim = action_dim
        self.grid_base_channels = max(16, self.encoder_dim // 4)
        self.fusion_dim = self.encoder_dim * 2

        if self.architecture == "conv_v1":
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
        elif self.architecture == "hybrid_v2":
            self.grid_encoder = HybridGridEncoder(
                grid_channels,
                self.encoder_dim,
                transformer_layers=self.transformer_layers,
                transformer_heads=self.transformer_heads,
            )
            self.state_encoder = nn.Sequential(
                nn.LayerNorm(state_dim),
                nn.Linear(state_dim, self.encoder_dim),
                nn.GELU(),
                nn.Linear(self.encoder_dim, self.encoder_dim),
                nn.GELU(),
            )
            self.fusion = nn.Sequential(
                nn.LayerNorm(self.encoder_dim * 2),
                nn.Linear(self.encoder_dim * 2, self.fusion_dim),
                nn.GELU(),
                nn.Linear(self.fusion_dim, self.fusion_dim),
                nn.GELU(),
            )
            self.policy_head = nn.Sequential(
                nn.LayerNorm(self.fusion_dim),
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.GELU(),
            )
        else:
            self.grid_encoder = HiresHybridGridEncoder(
                grid_channels,
                self.encoder_dim,
                transformer_layers=self.transformer_layers,
                transformer_heads=self.transformer_heads,
            )
            self.state_encoder = nn.Sequential(
                nn.LayerNorm(state_dim),
                nn.Linear(state_dim, self.encoder_dim),
                nn.GELU(),
                nn.Linear(self.encoder_dim, self.encoder_dim),
                nn.GELU(),
            )
            self.fusion = nn.Sequential(
                nn.LayerNorm(self.encoder_dim * 2),
                nn.Linear(self.encoder_dim * 2, self.fusion_dim),
                nn.GELU(),
                nn.Linear(self.fusion_dim, self.fusion_dim),
                nn.GELU(),
            )
            self.policy_head = nn.Sequential(
                nn.LayerNorm(self.fusion_dim),
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.GELU(),
            )
        self.actor = nn.Linear(self.hidden_size, action_dim)
        self.critic = nn.Linear(self.hidden_size, 1)

    def export_config(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "encoder_dim": self.encoder_dim,
            "architecture": self.architecture,
            "transformer_layers": self.transformer_layers,
            "transformer_heads": self.transformer_heads,
        }

    def prepare_for_device(self) -> None:
        try:
            self.grid_encoder.to(memory_format=torch.channels_last)
        except (RuntimeError, TypeError):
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
        if grid_flat.device.type == "cuda":
            grid_flat = grid_flat.contiguous(memory_format=torch.channels_last)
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
