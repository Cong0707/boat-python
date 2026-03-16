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
    "hidden_size": 160,
    "encoder_dim": 80,
    "architecture": "scan_ring_v2",
    "transformer_layers": 0,
    "transformer_heads": 0,
}

BASE_STATE_FEATURES = 10
ROUTE_TOKEN_FEATURES = 4
PLANNER_FEATURES = 6
SCAN_MAX_DISTANCE_VALUE = 50.0
SCAN_FORWARD_MARKER_VALUE = 51.0
SCAN_REAR_MARKER_VALUE = -1.0


def _split_state_layout(state_dim: int) -> tuple[int, int, int]:
    base_state_dim = min(BASE_STATE_FEATURES, int(state_dim))
    planner_feature_dim = 0
    if state_dim >= BASE_STATE_FEATURES + PLANNER_FEATURES:
        route_candidate = int(state_dim) - BASE_STATE_FEATURES - PLANNER_FEATURES
        if route_candidate >= 0 and route_candidate % ROUTE_TOKEN_FEATURES == 0:
            planner_feature_dim = PLANNER_FEATURES
    route_feature_dim = max(0, int(state_dim) - base_state_dim - planner_feature_dim)
    route_feature_dim -= route_feature_dim % ROUTE_TOKEN_FEATURES
    return base_state_dim, route_feature_dim, planner_feature_dim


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

    architecture = architecture if architecture in {"conv_v1", "hybrid_v2", "hybrid_v3", "route_hybrid_v1", "scan_ring_v1", "scan_ring_v2"} else default_architecture
    hidden_size = max(64, int(hidden_size))
    encoder_dim = max(32, int(encoder_dim))
    if architecture in {"conv_v1", "scan_ring_v1", "scan_ring_v2"}:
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


class CircularScanResidualBlock(nn.Module):
    def __init__(self, channels: int, *, dilation: int) -> None:
        super().__init__()
        groups = _group_norm_groups(channels)
        padding = dilation * 2
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=padding,
            dilation=dilation,
            padding_mode="circular",
            bias=False,
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=padding,
            dilation=dilation,
            padding_mode="circular",
            bias=False,
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return residual + self.act(x)


class RingScanEncoder(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        state_dim: int,
        fusion_dim: int,
        encoder_dim: int,
    ) -> None:
        super().__init__()
        scan_channels = max(32, encoder_dim)
        scan_input_channels = 5
        pooled_bins = 16
        self.register_buffer(
            "angle_basis",
            torch.linspace(-torch.pi, torch.pi, steps=121, dtype=torch.float32)[:-1],
            persistent=False,
        )
        self.scan_stem = nn.Sequential(
            nn.Conv1d(scan_input_channels, scan_channels, kernel_size=7, padding=3, padding_mode="circular", bias=False),
            nn.GroupNorm(_group_norm_groups(scan_channels), scan_channels),
            nn.GELU(),
            nn.Conv1d(scan_channels, scan_channels, kernel_size=5, padding=2, padding_mode="circular", bias=False),
            nn.GroupNorm(_group_norm_groups(scan_channels), scan_channels),
            nn.GELU(),
        )
        self.scan_blocks = nn.Sequential(
            CircularScanResidualBlock(scan_channels, dilation=1),
            CircularScanResidualBlock(scan_channels, dilation=2),
            CircularScanResidualBlock(scan_channels, dilation=4),
            CircularScanResidualBlock(scan_channels, dilation=8),
        )
        self.scan_avg_pool = nn.AdaptiveAvgPool1d(pooled_bins)
        self.scan_max_pool = nn.AdaptiveMaxPool1d(pooled_bins)
        self.scan_encoder = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(scan_channels * pooled_bins * 2),
            nn.Linear(scan_channels * pooled_bins * 2, fusion_dim),
            nn.GELU(),
        )
        self.state_encoder = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, encoder_dim),
            nn.GELU(),
            nn.Linear(encoder_dim, encoder_dim),
            nn.GELU(),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(fusion_dim + encoder_dim),
            nn.Linear(fusion_dim + encoder_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
        )

    def _prepare_scan(self, grid: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = grid.shape
        scan = grid.reshape(batch_size, channels * height, width)
        raw = scan[:, :1]
        distance = raw.clamp(0.0, SCAN_MAX_DISTANCE_VALUE) / SCAN_MAX_DISTANCE_VALUE
        forward = (raw >= SCAN_FORWARD_MARKER_VALUE - 0.5).float()
        rear = (raw <= SCAN_REAR_MARKER_VALUE + 0.5).float()
        if self.angle_basis.numel() != width:
            angle_basis = torch.linspace(-torch.pi, torch.pi, steps=width + 1, dtype=raw.dtype, device=raw.device)[:-1]
        else:
            angle_basis = self.angle_basis.to(device=raw.device, dtype=raw.dtype)
        angle_sin = angle_basis.sin().view(1, 1, width).expand(batch_size, -1, -1)
        angle_cos = angle_basis.cos().view(1, 1, width).expand(batch_size, -1, -1)
        return torch.cat((distance, forward, rear, angle_sin, angle_cos), dim=1)

    def forward(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        scan = self._prepare_scan(grid)
        scan_features = self.scan_blocks(self.scan_stem(scan))
        pooled = torch.cat((self.scan_avg_pool(scan_features), self.scan_max_pool(scan_features)), dim=1)
        encoded_scan = self.scan_encoder(pooled)
        encoded_state = self.state_encoder(state)
        return self.output(torch.cat((encoded_scan, encoded_state), dim=-1))


class CircularDepthwiseSeparableBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 5,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        padding = dilation * ((kernel_size - 1) // 2)
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            padding_mode="circular",
            bias=False,
        )
        self.depthwise_norm = nn.GroupNorm(_group_norm_groups(in_channels), in_channels)
        self.project = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.project_norm = nn.GroupNorm(_group_norm_groups(out_channels), out_channels)
        self.residual = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        )
        self.residual_norm = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.GroupNorm(_group_norm_groups(out_channels), out_channels)
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual_norm(self.residual(x))
        x = self.act(self.depthwise_norm(self.depthwise(x)))
        x = self.project_norm(self.project(x))
        return self.act(x + residual)


class StateFiLM(nn.Module):
    def __init__(self, state_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, channels * 2),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        scale, bias = self.proj(state).chunk(2, dim=-1)
        return x * (1.0 + 0.2 * scale.unsqueeze(-1)) + 0.2 * bias.unsqueeze(-1)


class StateAttentionPool(nn.Module):
    def __init__(self, state_dim: int, channels: int) -> None:
        super().__init__()
        self.query = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, channels),
            nn.Tanh(),
        )
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        tokens = x.transpose(1, 2)
        query = self.query(state).unsqueeze(1)
        weights = torch.softmax((tokens * query).sum(dim=-1) * self.scale, dim=-1)
        return (tokens * weights.unsqueeze(-1)).sum(dim=1)


class RingScanEncoderV2(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        state_dim: int,
        fusion_dim: int,
        encoder_dim: int,
    ) -> None:
        super().__init__()
        stem_dim = max(24, encoder_dim // 2)
        scan_dim = max(32, encoder_dim)
        sector_dim = max(24, encoder_dim // 2)
        sector_bins = 8
        scan_input_channels = 5
        self.register_buffer(
            "angle_basis",
            torch.linspace(-torch.pi, torch.pi, steps=121, dtype=torch.float32)[:-1],
            persistent=False,
        )
        self.state_context = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, fusion_dim),
            nn.SiLU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.SiLU(),
        )
        self.scan_stem = nn.Sequential(
            nn.Conv1d(
                scan_input_channels,
                stem_dim,
                kernel_size=5,
                stride=2,
                padding=2,
                padding_mode="circular",
                bias=False,
            ),
            nn.GroupNorm(_group_norm_groups(stem_dim), stem_dim),
            nn.SiLU(),
        )
        self.scan_stage1 = CircularDepthwiseSeparableBlock(stem_dim, scan_dim, stride=2)
        self.scan_stage2 = nn.Sequential(
            CircularDepthwiseSeparableBlock(scan_dim, scan_dim, dilation=1),
            CircularDepthwiseSeparableBlock(scan_dim, scan_dim, dilation=2),
            CircularDepthwiseSeparableBlock(scan_dim, scan_dim, dilation=3),
        )
        self.stem_modulation = StateFiLM(fusion_dim, stem_dim)
        self.scan_modulation = StateFiLM(fusion_dim, scan_dim)
        self.attention_pool = StateAttentionPool(fusion_dim, scan_dim)
        self.sector_pool = nn.AdaptiveAvgPool1d(sector_bins)
        self.sector_reduce = nn.Sequential(
            nn.Conv1d(scan_dim, sector_dim, kernel_size=1, bias=False),
            nn.GroupNorm(_group_norm_groups(sector_dim), sector_dim),
            nn.SiLU(),
        )
        fused_dim = scan_dim * 3 + sector_dim * sector_bins + fusion_dim
        self.output = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, fusion_dim),
            nn.SiLU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.SiLU(),
        )

    def _prepare_scan(self, grid: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = grid.shape
        scan = grid.reshape(batch_size, channels * height, width)
        raw = scan[:, :1]
        distance = raw.clamp(0.0, SCAN_MAX_DISTANCE_VALUE) / SCAN_MAX_DISTANCE_VALUE
        forward = (raw >= SCAN_FORWARD_MARKER_VALUE - 0.5).float()
        rear = (raw <= SCAN_REAR_MARKER_VALUE + 0.5).float()
        if self.angle_basis.numel() != width:
            angle_basis = torch.linspace(-torch.pi, torch.pi, steps=width + 1, dtype=raw.dtype, device=raw.device)[:-1]
        else:
            angle_basis = self.angle_basis.to(device=raw.device, dtype=raw.dtype)
        angle_sin = angle_basis.sin().view(1, 1, width).expand(batch_size, -1, -1)
        angle_cos = angle_basis.cos().view(1, 1, width).expand(batch_size, -1, -1)
        return torch.cat((distance, forward, rear, angle_sin, angle_cos), dim=1)

    def forward(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        scan = self._prepare_scan(grid)
        state_context = self.state_context(state)
        scan_features = self.scan_stem(scan)
        scan_features = self.stem_modulation(scan_features, state_context)
        scan_features = self.scan_stage1(scan_features)
        scan_features = self.scan_modulation(scan_features, state_context)
        scan_features = self.scan_stage2(scan_features)
        scan_features = self.scan_modulation(scan_features, state_context)
        pooled_attention = self.attention_pool(scan_features, state_context)
        pooled_stats = torch.cat(
            (
                scan_features.mean(dim=-1),
                scan_features.amax(dim=-1),
                pooled_attention,
            ),
            dim=-1,
        )
        sector_features = self.sector_reduce(self.sector_pool(scan_features)).flatten(1)
        return self.output(torch.cat((pooled_stats, sector_features, state_context), dim=-1))


class RouteAwareFusionEncoder(nn.Module):
    def __init__(
        self,
        grid_channels: int,
        state_dim: int,
        fusion_dim: int,
        encoder_dim: int,
        *,
        transformer_layers: int,
        transformer_heads: int,
    ) -> None:
        super().__init__()
        stem_dim = max(32, encoder_dim // 2)
        mid_dim = max(48, (stem_dim + encoder_dim) // 2)
        self.base_state_dim, self.route_feature_dim, self.planner_feature_dim = _split_state_layout(state_dim)
        self.route_token_count = self.route_feature_dim // ROUTE_TOKEN_FEATURES
        self.route_token_features = ROUTE_TOKEN_FEATURES
        self.map_stem = nn.Sequential(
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
        )
        self.map_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.base_state_encoder = nn.Sequential(
            nn.LayerNorm(self.base_state_dim),
            nn.Linear(self.base_state_dim, encoder_dim),
            nn.GELU(),
            nn.Linear(encoder_dim, encoder_dim),
        )
        self.route_encoder = (
            nn.Sequential(
                nn.LayerNorm(self.route_token_features),
                nn.Linear(self.route_token_features, encoder_dim),
                nn.GELU(),
                nn.Linear(encoder_dim, encoder_dim),
            )
            if self.route_token_count > 0
            else None
        )
        self.planner_encoder = (
            nn.Sequential(
                nn.LayerNorm(self.planner_feature_dim),
                nn.Linear(self.planner_feature_dim, encoder_dim),
                nn.GELU(),
                nn.Linear(encoder_dim, encoder_dim),
            )
            if self.planner_feature_dim > 0
            else None
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.map_position_embedding = nn.Parameter(torch.zeros(1, 16, encoder_dim))
        self.base_position_embedding = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.route_position_embedding = nn.Parameter(torch.zeros(1, self.route_token_count, encoder_dim))
        self.planner_position_embedding = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.base_type_embedding = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.map_type_embedding = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.route_type_embedding = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.planner_type_embedding = nn.Parameter(torch.zeros(1, 1, encoder_dim))
        self.token_mixer = nn.ModuleList(
            [TokenMixingBlock(encoder_dim, transformer_heads) for _ in range(max(1, transformer_layers))]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(encoder_dim * 3),
            nn.Linear(encoder_dim * 3, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
        )
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        nn.init.normal_(self.map_position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.base_position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.route_position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.planner_position_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.base_type_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.map_type_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.route_type_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.planner_type_embedding, mean=0.0, std=0.02)

    def forward(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        batch_size = state.shape[0]
        map_tokens = self.map_pool(self.map_stem(grid)).flatten(2).transpose(1, 2)
        map_tokens = map_tokens + self.map_position_embedding + self.map_type_embedding

        base_state = state[:, : self.base_state_dim]
        base_token = self.base_state_encoder(base_state).unsqueeze(1)
        base_token = base_token + self.base_position_embedding + self.base_type_embedding

        tokens = [
            self.cls_token.expand(batch_size, -1, -1),
            base_token,
            map_tokens,
        ]
        if self.route_token_count > 0 and self.route_encoder is not None:
            route_offset = self.base_state_dim
            route_state = state[:, route_offset : route_offset + self.route_feature_dim]
            route_state = route_state.reshape(batch_size, self.route_token_count, self.route_token_features)
            route_tokens = self.route_encoder(route_state)
            route_tokens = route_tokens + self.route_position_embedding + self.route_type_embedding
            tokens.append(route_tokens)
        if self.planner_feature_dim > 0 and self.planner_encoder is not None:
            planner_offset = self.base_state_dim + self.route_feature_dim
            planner_state = state[:, planner_offset : planner_offset + self.planner_feature_dim]
            planner_token = self.planner_encoder(planner_state).unsqueeze(1)
            planner_token = planner_token + self.planner_position_embedding + self.planner_type_embedding
            tokens.append(planner_token)
        fused_tokens = torch.cat(tokens, dim=1)
        for block in self.token_mixer:
            fused_tokens = block(fused_tokens)
        cls_token = fused_tokens[:, 0]
        pooled_tokens = fused_tokens[:, 1:]
        pooled_mean = pooled_tokens.mean(dim=1)
        pooled_max = pooled_tokens.amax(dim=1)
        return self.output(torch.cat((cls_token, pooled_mean, pooled_max), dim=-1))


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
        self.joint_encoder: nn.Module | None = None
        self.value_head: nn.Module | None = None
        _, self.route_feature_dim, self.planner_feature_dim = _split_state_layout(state_dim)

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
        elif self.architecture == "route_hybrid_v1":
            self.grid_encoder = None
            self.state_encoder = None
            self.fusion = None
            self.joint_encoder = RouteAwareFusionEncoder(
                grid_channels,
                state_dim,
                self.fusion_dim,
                self.encoder_dim,
                transformer_layers=self.transformer_layers,
                transformer_heads=self.transformer_heads,
            )
            self.policy_head = nn.Sequential(
                nn.LayerNorm(self.fusion_dim),
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
            )
        elif self.architecture == "scan_ring_v1":
            self.grid_encoder = None
            self.state_encoder = None
            self.fusion = None
            self.joint_encoder = RingScanEncoder(
                grid_channels,
                state_dim,
                self.fusion_dim,
                self.encoder_dim,
            )
            self.policy_head = nn.Sequential(
                nn.LayerNorm(self.fusion_dim),
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.GELU(),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.GELU(),
            )
        elif self.architecture == "scan_ring_v2":
            self.grid_encoder = None
            self.state_encoder = None
            self.fusion = None
            self.joint_encoder = RingScanEncoderV2(
                grid_channels,
                state_dim,
                self.fusion_dim,
                self.encoder_dim,
            )
            self.policy_head = nn.Sequential(
                nn.LayerNorm(self.fusion_dim),
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.SiLU(),
            )
            self.value_head = nn.Sequential(
                nn.LayerNorm(self.fusion_dim),
                nn.Linear(self.fusion_dim, self.hidden_size),
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.SiLU(),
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
        if self.value_head is None:
            self.value_head = self.policy_head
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
            encoder_module = self.joint_encoder if self.joint_encoder is not None else self.grid_encoder
            if encoder_module is not None and not self.architecture.startswith("scan_ring"):
                encoder_module.to(memory_format=torch.channels_last)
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
        if grid_flat.device.type == "cuda" and not self.architecture.startswith("scan_ring"):
            grid_flat = grid_flat.contiguous(memory_format=torch.channels_last)
        state_flat = state.reshape(-1, state.shape[-1])
        if self.joint_encoder is not None:
            fused = self.joint_encoder(grid_flat, state_flat)
        else:
            grid_features = self.grid_encoder(grid_flat)
            state_features = self.state_encoder(state_flat)
            fused = self.fusion(torch.cat((grid_features, state_features), dim=-1))
        return fused.reshape(*leading_shape, -1)

    def encode(self, grid: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.encode_batch(grid, state)

    def project_latents(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actor_latent = self.policy_head(features)
        value_head = self.value_head if self.value_head is not None else self.policy_head
        critic_latent = value_head(features)
        return actor_latent, critic_latent

    def planner_prior_logits(self, state: torch.Tensor) -> torch.Tensor:
        if self.planner_feature_dim <= 0 or self.action_dim != 9:
            return state.new_zeros((state.shape[0], self.action_dim))
        planner_offset = BASE_STATE_FEATURES + self.route_feature_dim
        planner = state[:, planner_offset : planner_offset + self.planner_feature_dim]
        heading_error = planner[:, 2]
        speed_error = planner[:, 4]
        curve_severity = planner[:, 5].clamp(0.0, 1.0)
        steer_left = (-heading_error).clamp(min=0.0)
        steer_right = heading_error.clamp(min=0.0)
        steer_strength = heading_error.abs().clamp(0.0, 1.5)
        throttle_strength = speed_error.clamp(min=0.0)
        coast_strength = (-speed_error).clamp(min=0.0)
        prior = state.new_full((state.shape[0], self.action_dim), -0.6)
        prior[:, 0] = 0.25 + coast_strength * (0.7 + 0.6 * curve_severity)
        prior[:, 1] = throttle_strength * (1.1 - 0.35 * steer_strength)
        prior[:, 2] = -2.0
        prior[:, 3] = steer_left * (0.9 + 0.5 * curve_severity) + 0.25 * coast_strength
        prior[:, 4] = steer_right * (0.9 + 0.5 * curve_severity) + 0.25 * coast_strength
        prior[:, 5] = throttle_strength * (0.8 + 1.3 * steer_left + 0.5 * curve_severity) + 0.35 * steer_left
        prior[:, 6] = throttle_strength * (0.8 + 1.3 * steer_right + 0.5 * curve_severity) + 0.35 * steer_right
        prior[:, 7] = -2.2
        prior[:, 8] = -2.2
        return prior * 1.35

    def actor_logits(self, latent: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.actor(latent) + self.planner_prior_logits(state)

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
        actor_latent, critic_latent = self.project_latents(features)
        logits = self.actor_logits(actor_latent, state.reshape(-1, state.shape[-1]))
        values = self.critic(critic_latent).squeeze(-1)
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
        _, critic_latent = self.project_latents(features)
        values = self.critic(critic_latent).squeeze(-1)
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
        actor_latent, critic_latent = self.project_latents(features.reshape(-1, features.shape[-1]))
        flat_state = state.reshape(-1, state.shape[-1])
        logits = self.actor_logits(actor_latent, flat_state).reshape(*features.shape[:-1], self.action_dim)
        values = self.critic(critic_latent).squeeze(-1).reshape(*features.shape[:-1])
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), values, dist.entropy()

    def evaluate_actions(
        self,
        grid: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.encode_batch(grid, state)
        actor_latent, critic_latent = self.project_latents(features)
        logits = self.actor_logits(actor_latent, state.reshape(-1, state.shape[-1]))
        values = self.critic(critic_latent).squeeze(-1)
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
        actor_latent, critic_latent = self.policy.project_latents(features)
        logits = self.policy.actor_logits(actor_latent, state.reshape(-1, state.shape[-1]))
        values = self.policy.critic(critic_latent).squeeze(-1)
        return logits, values, hidden[0], hidden[1]
