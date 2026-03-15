from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import torch

from .model import BoatPolicy


@dataclass
class PPOConfig:
    rollout_steps: int = 128
    ppo_epochs: int = 2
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
        pin_memory: bool = False,
    ) -> None:
        self.device = device
        self.pin_memory = bool(pin_memory) and device.type == "cpu"
        self.copy_non_blocking = False
        self.grid = self._zeros((rollout_steps, num_envs, *grid_shape), dtype=torch.float32)
        self.state = self._zeros((rollout_steps, num_envs, state_dim), dtype=torch.float32)
        self.actions = self._zeros((rollout_steps, num_envs), dtype=torch.long)
        self.logprobs = self._zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.values = self._zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.rewards = self._zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.dones = self._zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.valid = self._zeros((rollout_steps, num_envs), dtype=torch.float32)
        self.copy_non_blocking = self.pin_memory and torch.cuda.is_available()
        self.length = 0

    def _zeros(self, shape: tuple[int, ...], *, dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.zeros(shape, dtype=dtype, device=self.device)
        if self.pin_memory:
            try:
                tensor = tensor.pin_memory()
            except (RuntimeError, torch.AcceleratorError):
                self.pin_memory = False
        return tensor

    def set_initial_hidden(self, hidden: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.length = 0
        return

    def add(
        self,
        step: int,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
        logprobs: torch.Tensor,
        values: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        valid: torch.Tensor,
        episode_starts: torch.Tensor,
    ) -> None:
        self.grid[step].copy_(obs["grid"], non_blocking=self.copy_non_blocking)
        self.state[step].copy_(obs["state"], non_blocking=self.copy_non_blocking)
        self.actions[step].copy_(actions, non_blocking=self.copy_non_blocking)
        self.logprobs[step].copy_(logprobs, non_blocking=self.copy_non_blocking)
        self.values[step].copy_(values, non_blocking=self.copy_non_blocking)
        self.rewards[step].copy_(rewards, non_blocking=self.copy_non_blocking)
        self.dones[step].copy_(dones.float(), non_blocking=self.copy_non_blocking)
        self.valid[step].copy_(valid.float(), non_blocking=self.copy_non_blocking)
        self.length = max(self.length, step + 1)

    def compute_returns(self, last_values: torch.Tensor, gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
        step_count = max(0, min(int(self.length), int(self.rewards.size(0))))
        rewards = self.rewards[:step_count]
        dones = self.dones[:step_count]
        values = self.values[:step_count]
        valid = self.valid[:step_count]
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros_like(last_values)
        for step in reversed(range(step_count)):
            valid_mask = valid[step]
            next_values = last_values if step == step_count - 1 else values[step + 1]
            next_non_terminal = 1.0 - dones[step]
            delta = (rewards[step] + gamma * next_values * next_non_terminal - values[step]) * valid_mask
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            last_gae = last_gae * valid_mask
            advantages[step] = last_gae
        returns = advantages + values
        return advantages, returns


def _resolve_sample_batch_size(
    config: PPOConfig,
    valid_samples: int,
    rollout_steps: int,
    grid_shape: tuple[int, ...],
    state_dim: int,
    device: torch.device,
    architecture: str = "",
) -> int:
    sample_batch_size = valid_samples
    if config.envs_per_batch > 0:
        sample_batch_size = min(valid_samples, max(1, int(config.envs_per_batch)) * rollout_steps)
    if device.type != "cuda":
        return max(1, sample_batch_size)
    sample_float_count = int(math.prod(grid_shape)) + int(state_dim) + 5
    target_float_budget = 6_000_000
    safe_batch_size = max(128, target_float_budget // max(1, sample_float_count))
    if architecture == "scan_ring_v1":
        safe_batch_size = min(safe_batch_size, 256)
    if architecture == "scan_ring_v2":
        safe_batch_size = min(safe_batch_size, 512)
    return max(1, min(sample_batch_size, safe_batch_size))


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    if "out of memory" in message:
        return True
    torch_oom = getattr(torch, "OutOfMemoryError", None)
    return torch_oom is not None and isinstance(exc, torch_oom)


def _move_minibatch_to_device(
    tensor: torch.Tensor,
    device: torch.device,
    *,
    non_blocking: bool,
) -> torch.Tensor:
    if tensor.device == device:
        return tensor
    if device.type == "cuda" and tensor.device.type == "cpu" and non_blocking and not tensor.is_pinned():
        tensor = tensor.pin_memory()
    return tensor.to(device, non_blocking=non_blocking)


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
    amp_dtype: torch.dtype = torch.float16,
) -> dict[str, float]:
    started_at = time.perf_counter()
    storage_device = storage.values.device
    step_count = max(0, min(int(storage.length), int(storage.actions.size(0))))
    if step_count <= 0:
        return {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "updates": 0.0,
            "timing_transfer_seconds": 0.0,
            "timing_eval_seconds": 0.0,
            "timing_backward_seconds": 0.0,
            "timing_step_seconds": 0.0,
            "timing_total_seconds": time.perf_counter() - started_at,
            "valid_fraction": 0.0,
            "epochs_used": 0.0,
            "rollout_steps_used": 0.0,
        }
    advantages, returns = storage.compute_returns(last_values.to(storage_device).detach(), config.gamma, config.gae_lambda)
    advantage_valid = storage.valid[:step_count] > 0.5
    if bool(advantage_valid.any().item()):
        valid_advantages = advantages[advantage_valid]
        normalized_advantages = (valid_advantages - valid_advantages.mean()) / valid_advantages.std().clamp_min(1.0e-6)
        advantages = torch.zeros_like(advantages)
        advantages[advantage_valid] = normalized_advantages

    rollout_steps = step_count
    copy_non_blocking = device.type == "cuda" and storage_device.type == "cpu" and storage.grid.is_pinned()
    transfer_seconds = 0.0

    flat_valid = (storage.valid[:step_count].reshape(-1) > 0.5)
    total_samples = int(flat_valid.numel())
    valid_samples = int(flat_valid.sum().item())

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
        "valid_fraction": 0.0 if total_samples <= 0 else float(valid_samples) / float(total_samples),
        "epochs_used": 0.0,
        "rollout_steps_used": float(step_count),
    }
    update_count = 0
    if valid_samples <= 0:
        metrics["timing_total_seconds"] = time.perf_counter() - started_at
        return metrics

    flat_grid = storage.grid[:step_count].reshape(-1, *storage.grid.shape[-3:])
    flat_state = storage.state[:step_count].reshape(-1, storage.state.shape[-1])
    flat_actions = storage.actions[:step_count].reshape(-1)
    flat_old_logprobs = storage.logprobs[:step_count].reshape(-1)
    flat_old_values = storage.values[:step_count].reshape(-1)
    flat_advantages = advantages.reshape(-1)
    flat_returns = returns.reshape(-1)
    valid_indices = torch.nonzero(flat_valid, as_tuple=False).flatten()
    sample_batch_size = _resolve_sample_batch_size(
        config,
        valid_samples,
        rollout_steps,
        tuple(storage.grid.shape[-3:]),
        int(storage.state.shape[-1]),
        device,
        getattr(policy, "architecture", ""),
    )
    effective_epochs = max(1, min(int(config.ppo_epochs), int(round(int(config.ppo_epochs) * metrics["valid_fraction"]))))
    metrics["epochs_used"] = float(effective_epochs)
    dynamic_batch_size = int(sample_batch_size)

    for _ in range(effective_epochs):
        sample_order = torch.randperm(valid_samples, device=storage_device)
        sample_cursor = 0
        while sample_cursor < valid_samples:
            current_batch_size = min(dynamic_batch_size, valid_samples - sample_cursor)
            sample_batch = sample_order[sample_cursor : sample_cursor + current_batch_size]
            batch_indices = valid_indices.index_select(0, sample_batch)
            batch_grid = None
            batch_state = None
            batch_actions = None
            batch_old_logprobs = None
            batch_old_values = None
            batch_advantages = None
            batch_returns = None
            new_logprobs = None
            new_values = None
            entropy = None
            try:
                transfer_started_at = time.perf_counter()
                batch_grid = _move_minibatch_to_device(flat_grid.index_select(0, batch_indices), device, non_blocking=copy_non_blocking)
                batch_state = _move_minibatch_to_device(flat_state.index_select(0, batch_indices), device, non_blocking=copy_non_blocking)
                batch_actions = _move_minibatch_to_device(flat_actions.index_select(0, batch_indices), device, non_blocking=copy_non_blocking)
                batch_old_logprobs = _move_minibatch_to_device(
                    flat_old_logprobs.index_select(0, batch_indices),
                    device,
                    non_blocking=copy_non_blocking,
                )
                batch_old_values = _move_minibatch_to_device(
                    flat_old_values.index_select(0, batch_indices),
                    device,
                    non_blocking=copy_non_blocking,
                )
                batch_advantages = _move_minibatch_to_device(
                    flat_advantages.index_select(0, batch_indices),
                    device,
                    non_blocking=copy_non_blocking,
                )
                batch_returns = _move_minibatch_to_device(
                    flat_returns.index_select(0, batch_indices),
                    device,
                    non_blocking=copy_non_blocking,
                )
                transfer_seconds += time.perf_counter() - transfer_started_at
                eval_started_at = time.perf_counter()
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    new_logprobs, new_values, entropy = policy.evaluate_actions(batch_grid, batch_state, batch_actions)
                metrics["timing_eval_seconds"] += time.perf_counter() - eval_started_at
                new_logprobs = new_logprobs.float()
                new_values = new_values.float()
                entropy = entropy.float()
                valid_count = float(max(1, batch_actions.numel()))
                ratio = (new_logprobs - batch_old_logprobs).exp()
                surrogate_a = ratio * batch_advantages
                surrogate_b = ratio.clamp(1.0 - config.clip_coef, 1.0 + config.clip_coef) * batch_advantages
                policy_loss = -torch.min(surrogate_a, surrogate_b).sum() / valid_count

                value_delta = new_values - batch_old_values
                clipped_values = batch_old_values + value_delta.clamp(-config.clip_coef, config.clip_coef)
                value_loss_unclipped = (new_values - batch_returns).pow(2)
                value_loss_clipped = (clipped_values - batch_returns).pow(2)
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).sum() / valid_count

                entropy_bonus = entropy.sum() / valid_count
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
                sample_cursor += current_batch_size
            except RuntimeError as exc:
                if not _is_cuda_oom(exc) or device.type != "cuda" or current_batch_size <= 1:
                    raise
                optimizer.zero_grad(set_to_none=True)
                dynamic_batch_size = max(1, current_batch_size // 2)
                print(
                    f"ppo_minibatch_oom architecture={getattr(policy, 'architecture', '-')} "
                    f"reduce_batch={current_batch_size}->{dynamic_batch_size}"
                )
                del batch_grid, batch_state, batch_actions, batch_old_logprobs, batch_old_values, batch_advantages, batch_returns
                del new_logprobs, new_values, entropy
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

    metrics["timing_transfer_seconds"] = transfer_seconds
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
