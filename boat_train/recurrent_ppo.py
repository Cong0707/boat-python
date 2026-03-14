from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import torch

from .model import BoatPolicy


@dataclass
class PPOConfig:
    rollout_steps: int = 128
    ppo_epochs: int = 4
    envs_per_batch: int = 0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    learning_rate: float = 3.0e-4
    max_grad_norm: float = 0.5


class RolloutStorage:
    def __init__(
        self,
        rollout_steps: int,
        num_envs: int,
        grid_shape: tuple[int, ...],
        state_dim: int,
        hidden_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.grid = torch.zeros((rollout_steps, num_envs, *grid_shape), dtype=torch.float32, device=device)
        self.state = torch.zeros((rollout_steps, num_envs, state_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((rollout_steps, num_envs), dtype=torch.long, device=device)
        self.logprobs = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        self.values = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=device)
        self.episode_starts = torch.zeros((rollout_steps, num_envs), dtype=torch.bool, device=device)
        self.initial_h = torch.zeros((1, num_envs, hidden_size), dtype=torch.float32, device=device)
        self.initial_c = torch.zeros((1, num_envs, hidden_size), dtype=torch.float32, device=device)

    def set_initial_hidden(self, hidden: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.initial_h.copy_(hidden[0].detach())
        self.initial_c.copy_(hidden[1].detach())

    def add(
        self,
        step: int,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        logprobs: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        episode_starts: torch.Tensor,
    ) -> None:
        self.grid[step].copy_(obs["grid"])
        self.state[step].copy_(obs["state"])
        self.actions[step].copy_(actions)
        self.logprobs[step].copy_(logprobs)
        self.values[step].copy_(values)
        self.rewards[step].copy_(rewards)
        self.dones[step].copy_(dones.float())
        self.episode_starts[step].copy_(episode_starts)

    def compute_returns(self, last_values: torch.Tensor, gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros_like(last_values)
        for step in reversed(range(self.rewards.size(0))):
            next_values = last_values if step == self.rewards.size(0) - 1 else self.values[step + 1]
            next_non_terminal = 1.0 - self.dones[step]
            delta = self.rewards[step] + gamma * next_values * next_non_terminal - self.values[step]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[step] = last_gae
        returns = advantages + self.values
        return advantages, returns


def ppo_update(
    policy: BoatPolicy,
    optimizer: torch.optim.Optimizer,
    storage: RolloutStorage,
    last_values: torch.Tensor,
    config: PPOConfig,
    device: torch.device,
    *,
    grad_scaler: torch.cuda.amp.GradScaler | None = None,
    amp_enabled: bool = False,
) -> dict[str, float]:
    started_at = time.perf_counter()
    storage_device = storage.values.device
    advantages, returns = storage.compute_returns(last_values.to(storage_device), config.gamma, config.gae_lambda)
    advantages = (advantages - advantages.mean()) / (advantages.std().clamp_min(1.0e-6))

    num_envs = storage.actions.size(1)
    envs_per_batch = num_envs if config.envs_per_batch <= 0 else min(num_envs, config.envs_per_batch)
    transfer_started_at = time.perf_counter()
    copy_non_blocking = device.type == "cuda" and storage_device.type == "cpu" and storage.grid.is_pinned()
    grid = storage.grid.to(device, non_blocking=copy_non_blocking)
    state = storage.state.to(device, non_blocking=copy_non_blocking)
    actions = storage.actions.to(device, non_blocking=copy_non_blocking)
    old_logprobs = storage.logprobs.to(device, non_blocking=copy_non_blocking)
    old_values = storage.values.to(device, non_blocking=copy_non_blocking)
    batch_advantages_all = advantages.to(device, non_blocking=copy_non_blocking)
    batch_returns_all = returns.to(device, non_blocking=copy_non_blocking)
    episode_starts_all = storage.episode_starts.to(device, non_blocking=copy_non_blocking)
    initial_h = storage.initial_h.to(device, non_blocking=copy_non_blocking)
    initial_c = storage.initial_c.to(device, non_blocking=copy_non_blocking)
    transfer_seconds = time.perf_counter() - transfer_started_at

    policy_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    value_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    entropy_sum = torch.zeros((), dtype=torch.float32, device=device)
    metrics = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "updates": 0.0,
        "timing_transfer_seconds": transfer_seconds,
        "timing_eval_seconds": 0.0,
        "timing_backward_seconds": 0.0,
        "timing_step_seconds": 0.0,
        "timing_total_seconds": 0.0,
    }
    update_count = 0

    for _ in range(config.ppo_epochs):
        env_order = torch.randperm(num_envs, device=device)
        for env_batch in env_order.split(envs_per_batch):
            batch_grid = grid[:, env_batch]
            batch_state = state[:, env_batch]
            batch_actions = actions[:, env_batch]
            batch_old_logprobs = old_logprobs[:, env_batch]
            batch_old_values = old_values[:, env_batch]
            batch_advantages = batch_advantages_all[:, env_batch]
            batch_returns = batch_returns_all[:, env_batch]
            episode_starts = episode_starts_all[:, env_batch]
            hidden = (
                initial_h[:, env_batch],
                initial_c[:, env_batch],
            )

            eval_started_at = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                new_logprobs, new_values, entropy = policy.evaluate_sequence(
                    batch_grid,
                    batch_state,
                    hidden,
                    episode_starts,
                    batch_actions,
                )
            metrics["timing_eval_seconds"] += time.perf_counter() - eval_started_at
            new_logprobs = new_logprobs.float()
            new_values = new_values.float()
            entropy = entropy.float()
            ratio = (new_logprobs - batch_old_logprobs).exp()
            surrogate_a = ratio * batch_advantages
            surrogate_b = ratio.clamp(1.0 - config.clip_coef, 1.0 + config.clip_coef) * batch_advantages
            policy_loss = -torch.min(surrogate_a, surrogate_b).mean()

            value_delta = new_values - batch_old_values
            clipped_values = batch_old_values + value_delta.clamp(-config.clip_coef, config.clip_coef)
            value_loss_unclipped = (new_values - batch_returns).pow(2)
            value_loss_clipped = (clipped_values - batch_returns).pow(2)
            value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

            entropy_bonus = entropy.mean()
            loss = policy_loss + config.vf_coef * value_loss - config.ent_coef * entropy_bonus

            optimizer.zero_grad(set_to_none=True)
            backward_started_at = time.perf_counter()
            if amp_enabled and grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            metrics["timing_backward_seconds"] += time.perf_counter() - backward_started_at
            step_started_at = time.perf_counter()
            if amp_enabled and grad_scaler is not None:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()
            metrics["timing_step_seconds"] += time.perf_counter() - step_started_at

            policy_loss_sum += policy_loss.detach()
            value_loss_sum += value_loss.detach()
            entropy_sum += entropy_bonus.detach()
            update_count += 1

    metrics["updates"] = float(update_count)
    if update_count > 0:
        metrics["policy_loss"] = float((policy_loss_sum / update_count).cpu())
        metrics["value_loss"] = float((value_loss_sum / update_count).cpu())
        metrics["entropy"] = float((entropy_sum / update_count).cpu())
    metrics["timing_total_seconds"] = time.perf_counter() - started_at
    return metrics


def save_checkpoint(
    checkpoint_path: Path,
    policy: BoatPolicy,
    optimizer: torch.optim.Optimizer,
    schema: dict[str, Any],
    train_args: dict[str, Any],
    runtime_state: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "schema": schema,
            "train_args": train_args,
            "runtime_state": dict(runtime_state or {}),
        },
        checkpoint_path,
    )
