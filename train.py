from __future__ import annotations

import argparse
import copy
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
import signal
import time
from typing import Any

import torch

from boat_train.env import BoatSimEnv
from boat_train.live_preview import LivePreviewWriter, ReplayRecorder
from boat_train.model import BoatPolicy, checkpoint_model_config, resolve_model_config
from boat_train.recurrent_ppo import PPOConfig, RolloutStorage, ppo_update


LATEST_CHECKPOINT_NAME = "boat_policy_latest.pt"


@dataclass
class PolicyWorker:
    model_index: int
    population_size: int
    env_start: int
    env_stop: int
    checkpoint_dir: Path
    policy: BoatPolicy
    optimizer: torch.optim.Optimizer
    optimizer_name: str
    grad_scaler: torch.cuda.amp.GradScaler | torch.amp.GradScaler | None
    hidden: tuple[torch.Tensor, torch.Tensor]
    episode_start: torch.Tensor
    best_episode_distance: float | None = None
    completed_episodes: int = 0

    @property
    def env_count(self) -> int:
        return self.env_stop - self.env_start

    def slice_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "grid": obs["grid"][self.env_start : self.env_stop],
            "state": obs["state"][self.env_start : self.env_stop],
        }

    def slice_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor[self.env_start : self.env_stop]

    def note_episode_distance(self, episode_distance: float) -> None:
        distance = float(episode_distance)
        if self.best_episode_distance is None or distance > self.best_episode_distance:
            self.best_episode_distance = distance
        self.completed_episodes += 1

    def checkpoint_schema(self, env_schema: dict[str, Any], model_config: dict[str, int]) -> dict[str, Any]:
        schema = dict(env_schema)
        schema["model_config"] = dict(model_config)
        schema["model_index"] = int(self.model_index)
        schema["population_size"] = int(self.population_size)
        return schema


@dataclass
class ChampionSnapshot:
    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    model_index: int
    population_size: int
    best_distance: float
    update: int
    total_steps: int


def extract_progress_distance(info: dict[str, Any]) -> float | None:
    raw_value = info.get("progress_distance")
    if raw_value is None:
        return None
    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


def update_episode_best_distances(
    episode_best_distances: list[float],
    infos: list[dict[str, Any]],
) -> None:
    for env_index, info in enumerate(infos):
        if env_index >= len(episode_best_distances):
            break
        progress_distance = extract_progress_distance(info)
        if progress_distance is None:
            continue
        if progress_distance > episode_best_distances[env_index]:
            episode_best_distances[env_index] = progress_distance


def reset_episode_best_distances(
    episode_best_distances: list[float],
    infos: list[dict[str, Any]],
    reset_mask: torch.Tensor,
) -> None:
    for env_index, should_reset in enumerate(reset_mask.tolist()):
        if not should_reset:
            continue
        progress_distance = extract_progress_distance(infos[env_index])
        episode_best_distances[env_index] = 0.0 if progress_distance is None else max(0.0, progress_distance)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PPO policy for the boat simulator.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=45999)
    parser.add_argument("--track", default="examples/oval_track.json")
    parser.add_argument("--net-profile", default="examples/net_profile_low_latency.json")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--rollout-steps", type=int, default=0)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--envs-per-batch", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--model-count", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--hidden-size", type=int, default=160)
    parser.add_argument("--encoder-dim", type=int, default=80)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--live-preview-path", default="artifacts/live_preview.json")
    parser.add_argument("--live-preview-interval", type=float, default=0.033)
    parser.add_argument("--live-preview-env-index", type=int, default=0)
    parser.add_argument("--replay-path", default="artifacts/live_replay.json")
    parser.add_argument("--replay-every-updates", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--stop-request-path")
    parser.add_argument("--workbench-url")
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=None)
    return parser.parse_args()


def configure_torch_runtime(device: torch.device) -> None:
    if device.type != "cuda":
        return
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
            torch.backends.cudnn.conv.fp32_precision = "tf32"
        if hasattr(torch.backends.cudnn, "rnn") and hasattr(torch.backends.cudnn.rnn, "fp32_precision"):
            torch.backends.cudnn.rnn.fp32_precision = "tf32"
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "tf32"
    return


def create_optimizer(policy: BoatPolicy, learning_rate: float, device: torch.device) -> tuple[torch.optim.Optimizer, str]:
    if device.type == "cuda":
        try:
            return torch.optim.Adam(policy.parameters(), lr=learning_rate, fused=True), "adam_fused"
        except (TypeError, RuntimeError):
            pass
    return torch.optim.Adam(policy.parameters(), lr=learning_rate), "adam"


def resolve_amp_dtype(device: torch.device, amp_enabled: bool) -> torch.dtype:
    if not amp_enabled or device.type != "cuda":
        return torch.float16
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def describe_amp_mode(device: torch.device, amp_enabled: bool, amp_dtype: torch.dtype) -> str:
    if not amp_enabled or device.type != "cuda":
        return "off"
    if amp_dtype == torch.bfloat16:
        return "bf16"
    return "fp16"


def create_grad_scaler(
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> torch.cuda.amp.GradScaler | torch.amp.GradScaler | None:
    if not amp_enabled or device.type != "cuda" or amp_dtype != torch.float16:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=amp_enabled)
    return torch.cuda.amp.GradScaler(enabled=amp_enabled)


def choose_rollout_steps(requested_rollout_steps: int, env_batch_size: int, model_count: int) -> int:
    if requested_rollout_steps > 0:
        return max(32, int(requested_rollout_steps))
    safe_model_count = max(1, int(model_count))
    envs_per_model = max(1, math.ceil(int(env_batch_size) / safe_model_count))
    if safe_model_count >= 8:
        target_samples_per_model = 2048
        max_rollout_steps = 96
    elif safe_model_count >= 4:
        target_samples_per_model = 3072
        max_rollout_steps = 128
    else:
        target_samples_per_model = 4096
        max_rollout_steps = 128
    rollout_steps = math.ceil(target_samples_per_model / envs_per_model)
    rollout_steps = max(32, min(max_rollout_steps, rollout_steps))
    return int(math.ceil(rollout_steps / 16.0) * 16)


def choose_min_rollout_steps(max_rollout_steps: int, model_count: int) -> int:
    safe_steps = max(1, int(max_rollout_steps))
    safe_model_count = max(1, int(model_count))
    if safe_model_count >= 8:
        return min(safe_steps, max(48, safe_steps - 32))
    if safe_model_count >= 4:
        return min(safe_steps, max(64, safe_steps - 16))
    return safe_steps


def choose_rollout_break_active_fraction(model_count: int) -> float:
    safe_model_count = max(1, int(model_count))
    if safe_model_count >= 8:
        return 0.45
    if safe_model_count >= 4:
        return 0.35
    return 0.0


def choose_rollout_storage_device(device: torch.device) -> tuple[torch.device, bool]:
    if device.type == "cuda":
        return torch.device("cpu"), True
    return device, False


def move_obs_to_device(obs: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda" and obs["grid"].is_pinned()
    return {
        "grid": obs["grid"].to(device, non_blocking=non_blocking),
        "state": obs["state"].to(device, non_blocking=non_blocking),
    }


def create_transfer_stream(device: torch.device) -> torch.cuda.Stream | None:
    if device.type != "cuda":
        return None
    return torch.cuda.Stream(device=device)


def start_move_obs_to_device(
    obs: dict[str, torch.Tensor],
    device: torch.device,
    transfer_stream: torch.cuda.Stream | None,
) -> dict[str, torch.Tensor]:
    if transfer_stream is None:
        return move_obs_to_device(obs, device)
    with torch.cuda.stream(transfer_stream):
        return move_obs_to_device(obs, device)


def wait_for_transfer_stream(device: torch.device, transfer_stream: torch.cuda.Stream | None) -> None:
    if transfer_stream is None or device.type != "cuda":
        return
    torch.cuda.current_stream(device).wait_stream(transfer_stream)


def extract_single_env_obs(obs: dict[str, torch.Tensor], env_index: int) -> dict[str, torch.Tensor]:
    return {
        "grid": obs["grid"][env_index : env_index + 1].clone(),
        "state": obs["state"][env_index : env_index + 1].clone(),
    }


def compact_population_info(info: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    state = info.get("state")
    if isinstance(state, dict):
        compact_state = {
            key: state[key]
            for key in ("x", "z", "vx", "vz", "yaw_deg", "yaw_velocity", "collision")
            if key in state
        }
        if compact_state:
            compact["state"] = compact_state
    terminal_reason = info.get("terminal_reason")
    if terminal_reason is not None:
        compact["terminal_reason"] = terminal_reason
    return compact


def clone_checkpoint_value_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: clone_checkpoint_value_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_checkpoint_value_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_checkpoint_value_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def write_checkpoint_payload(
    checkpoint_path: Path,
    *,
    model_state_dict: dict[str, Any],
    optimizer_state_dict: dict[str, Any],
    schema: dict[str, Any],
    train_args: dict[str, Any],
    runtime_state: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": optimizer_state_dict,
            "schema": schema,
            "train_args": train_args,
            "runtime_state": dict(runtime_state or {}),
        },
        checkpoint_path,
    )


def checkpoint_root_dir(workers: list[PolicyWorker], checkpoint_dir: str | Path | None = None) -> Path:
    if checkpoint_dir is not None:
        return Path(checkpoint_dir)
    if not workers:
        raise RuntimeError("没有可用 worker，无法确定 checkpoint 目录。")
    if len(workers) == 1:
        return workers[0].checkpoint_dir
    return workers[0].checkpoint_dir.parent


def latest_output_checkpoint_path(checkpoint_root: Path) -> Path:
    return checkpoint_root / LATEST_CHECKPOINT_NAME


def latest_checkpoint_in_dir(checkpoint_dir: Path) -> Path | None:
    if not checkpoint_dir.exists():
        return None
    candidates = sorted(checkpoint_dir.glob("*.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def listed_checkpoints_in_dir(checkpoint_dir: Path) -> list[Path]:
    if not checkpoint_dir.exists():
        return []
    return sorted(checkpoint_dir.glob("*.pt"))


def checkpoint_update_from_name(checkpoint_path: Path) -> int | None:
    match = re.fullmatch(r"boat_policy_(\d+)\.pt", checkpoint_path.name)
    if match is None:
        return None
    return int(match.group(1))


def checkpoint_runtime_signature(checkpoint_path: Path) -> tuple[int, int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    runtime_state = checkpoint.get("runtime_state") or {}
    return (
        max(0, int(runtime_state.get("update", 0))),
        max(0, int(runtime_state.get("total_steps", 0))),
    )


def load_checkpoint_schema(checkpoint_path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu")
    schema = checkpoint.get("schema") or {}
    return schema if isinstance(schema, dict) else {}


def discover_resume_reference_checkpoint(
    args: argparse.Namespace,
    *,
    checkpoint_root: Path | None = None,
) -> Path | None:
    root = Path(args.checkpoint_dir) if checkpoint_root is None else checkpoint_root
    if args.resume_checkpoint:
        return Path(args.resume_checkpoint)
    if not args.resume_latest:
        return None
    root_latest = latest_checkpoint_in_dir(root)
    if root_latest is not None:
        return root_latest
    model_dirs = sorted(path for path in root.glob("model_*") if path.is_dir())
    for model_dir in model_dirs:
        model_latest = latest_checkpoint_in_dir(model_dir)
        if model_latest is not None:
            return model_latest
    return None


def choose_population_resume_paths(workers: list[PolicyWorker]) -> list[Path] | None:
    if not workers:
        return []

    regular_checkpoint_maps: list[dict[int, Path]] = []
    for worker in workers:
        checkpoint_map: dict[int, Path] = {}
        for checkpoint_path in listed_checkpoints_in_dir(worker.checkpoint_dir):
            update = checkpoint_update_from_name(checkpoint_path)
            if update is None:
                continue
            checkpoint_map[update] = checkpoint_path
        regular_checkpoint_maps.append(checkpoint_map)

    if regular_checkpoint_maps and all(checkpoint_map for checkpoint_map in regular_checkpoint_maps):
        common_updates = set(regular_checkpoint_maps[0].keys())
        for checkpoint_map in regular_checkpoint_maps[1:]:
            common_updates &= set(checkpoint_map.keys())
        if common_updates:
            best_update = max(common_updates)
            return [checkpoint_map[best_update] for checkpoint_map in regular_checkpoint_maps]

    interrupted_paths = [worker.checkpoint_dir / "boat_policy_interrupted.pt" for worker in workers]
    if all(path.exists() for path in interrupted_paths):
        signatures = [checkpoint_runtime_signature(path) for path in interrupted_paths]
        if len(set(signatures)) == 1:
            return interrupted_paths

    return None


def prune_checkpoint_tree(checkpoint_root: Path, keep_paths: list[Path]) -> None:
    keep_resolved = {path.resolve() for path in keep_paths}
    if checkpoint_root.exists():
        for checkpoint_path in checkpoint_root.rglob("*.pt"):
            if checkpoint_path.resolve() in keep_resolved:
                continue
            checkpoint_path.unlink(missing_ok=True)
        nested_dirs = sorted(
            [path for path in checkpoint_root.rglob("*") if path.is_dir()],
            key=lambda path: len(path.parts),
            reverse=True,
        )
        for nested_dir in nested_dirs:
            try:
                nested_dir.rmdir()
            except OSError:
                continue


def best_worker_with_distance(workers: list[PolicyWorker]) -> tuple[PolicyWorker | None, float | None]:
    best_worker: PolicyWorker | None = None
    best_distance: float | None = None
    for worker in workers:
        worker_distance = worker.best_episode_distance
        if worker_distance is None:
            continue
        if best_distance is None or worker_distance > best_distance:
            best_distance = worker_distance
            best_worker = worker
    return best_worker, best_distance


def capture_champion_snapshot(
    worker: PolicyWorker,
    *,
    best_distance: float,
    update: int,
    total_steps: int,
) -> ChampionSnapshot:
    return ChampionSnapshot(
        model_state_dict=clone_checkpoint_value_to_cpu(worker.policy.state_dict()),
        optimizer_state_dict=clone_checkpoint_value_to_cpu(worker.optimizer.state_dict()),
        model_index=int(worker.model_index),
        population_size=int(worker.population_size),
        best_distance=float(best_distance),
        update=int(update),
        total_steps=int(total_steps),
    )


def update_champion_snapshot(
    champion_snapshot: ChampionSnapshot | None,
    workers: list[PolicyWorker],
    *,
    update: int,
    total_steps: int,
) -> ChampionSnapshot | None:
    best_worker, best_distance = best_worker_with_distance(workers)
    if best_worker is None or best_distance is None:
        return champion_snapshot
    if champion_snapshot is None or best_distance > champion_snapshot.best_distance:
        return capture_champion_snapshot(
            best_worker,
            best_distance=best_distance,
            update=update,
            total_steps=total_steps,
        )
    return champion_snapshot


def model_config_values_match(actual_value: Any, expected_value: Any) -> bool:
    if isinstance(expected_value, str):
        return str(actual_value) == expected_value
    if isinstance(expected_value, bool):
        return bool(actual_value) == expected_value
    if isinstance(expected_value, int):
        try:
            return int(actual_value) == expected_value
        except (TypeError, ValueError):
            return False
    return actual_value == expected_value


def maybe_resume_checkpoint(
    resume_checkpoint: str | Path | None,
    policy: BoatPolicy,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    expected_schema: dict[str, object] | None = None,
    expected_model_config: dict[str, int] | None = None,
) -> tuple[dict[str, object] | None, int, int, float | None]:
    if not resume_checkpoint:
        return None, 0, 0, None
    checkpoint_path = Path(resume_checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if expected_schema is not None:
        checkpoint_schema = checkpoint.get("schema") or {}
        mismatches: list[str] = []
        for key in ("grid_channels", "grid_height", "grid_width", "state_features", "action_space"):
            expected_value = expected_schema.get(key)
            if expected_value is None and key in {"grid_height", "grid_width"}:
                expected_value = expected_schema.get("grid_size")
            actual_value = checkpoint_schema.get(key)
            if actual_value is None and key in {"grid_height", "grid_width"}:
                actual_value = checkpoint_schema.get("grid_size")
            if expected_value is None or actual_value is None:
                continue
            if int(actual_value) != int(expected_value):
                mismatches.append(f"{key}: checkpoint={actual_value}, current={expected_value}")
        if expected_model_config is not None:
            checkpoint_config = checkpoint_model_config(checkpoint_schema)
            for key, expected_value in expected_model_config.items():
                actual_value = checkpoint_config.get(key)
                if actual_value is None:
                    continue
                if not model_config_values_match(actual_value, expected_value):
                    mismatches.append(f"model_config.{key}: checkpoint={actual_value}, current={expected_value}")
        if mismatches:
            raise RuntimeError(
                "checkpoint 与当前模拟器结构或模型宽度不兼容。"
                "请关闭“从目录中的最新 checkpoint 继续”，或使用新的权重目录。"
                f"差异：{'；'.join(mismatches)}"
            )
    policy.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    runtime_state = checkpoint.get("runtime_state") or {}
    resume_update = max(0, int(runtime_state.get("update", 0)))
    total_steps = max(0, int(runtime_state.get("total_steps", 0)))
    best_distance_raw = runtime_state.get("best_distance")
    best_distance: float | None = None
    if best_distance_raw is not None:
        try:
            best_distance = float(best_distance_raw)
        except (TypeError, ValueError):
            best_distance = None
    return checkpoint, resume_update, total_steps, best_distance


def format_timing_summary(timings: dict[str, float]) -> str:
    labels = [
        ("update_seconds", "upd"),
        ("policy_act_seconds", "act"),
        ("policy_act_step_seconds", "act1"),
        ("policy_act_max_seconds", "act1max"),
        ("env_step_seconds", "env"),
        ("env_rpc_seconds", "rpc"),
        ("env_convert_seconds", "conv"),
        ("storage_add_seconds", "store"),
        ("env_reset_seconds", "reset"),
        ("reset_rpc_seconds", "reset_rpc"),
        ("reset_convert_seconds", "reset_conv"),
        ("replay_record_seconds", "replay"),
        ("replay_start_seconds", "replay_arm"),
        ("live_preview_seconds", "preview"),
        ("value_seconds", "value"),
        ("ppo_seconds", "ppo"),
        ("ppo_transfer_seconds", "ppo_xfer"),
        ("ppo_eval_seconds", "ppo_eval"),
        ("ppo_backward_seconds", "ppo_bwd"),
        ("ppo_step_seconds", "ppo_step"),
        ("checkpoint_seconds", "ckpt"),
    ]
    parts: list[str] = []
    for key, label in labels:
        value = timings.get(key)
        if value is not None and value > 0.0:
            parts.append(f"{label}={value * 1000.0:.1f}ms")
    return " ".join(parts)


def build_population_preview(
    tracked_env_indices: list[int],
    infos: list[dict[str, Any]],
    actions_cpu: torch.Tensor,
    env_to_worker: list[PolicyWorker],
    env: BoatSimEnv,
    waiting_reset: torch.Tensor,
) -> list[dict[str, Any]]:
    population: list[dict[str, Any]] = []
    for env_index in tracked_env_indices:
        if env_index < 0 or env_index >= len(infos):
            continue
        worker = env_to_worker[env_index]
        population.append(
            {
                "env_index": int(env_index),
                "model_index": int(worker.model_index),
                "population_size": int(worker.population_size),
                "action_index": int(actions_cpu[env_index].item()),
                "action_mask": int(env.action_mask_for_index(int(actions_cpu[env_index].item()))),
                "done": bool(waiting_reset[env_index].item()),
                "info": compact_population_info(infos[env_index]),
            }
        )
    return population


def build_map_population_preview(
    infos: list[dict[str, Any]],
    actions_cpu: torch.Tensor,
    env_to_worker: list[PolicyWorker],
    env: BoatSimEnv,
    waiting_reset: torch.Tensor,
) -> list[dict[str, Any]]:
    population: list[dict[str, Any]] = []
    for env_index, info in enumerate(infos):
        worker = env_to_worker[env_index]
        action_index = int(actions_cpu[env_index].item())
        population.append(
            {
                "env_index": int(env_index),
                "model_index": int(worker.model_index),
                "population_size": int(worker.population_size),
                "action_index": action_index,
                "action_mask": int(env.action_mask_for_index(action_index)),
                "done": bool(waiting_reset[env_index].item()),
                "info": compact_population_info(info),
            }
        )
    return population


def build_cohort_groups(workers: list[PolicyWorker]) -> list[list[int]]:
    if not workers:
        return []
    max_env_count = max(worker.env_count for worker in workers)
    groups: list[list[int]] = []
    for slot_index in range(max_env_count):
        members = [
            worker.env_start + slot_index
            for worker in workers
            if slot_index < worker.env_count
        ]
        if members:
            groups.append(members)
    return groups


def build_env_group_index(groups: list[list[int]], batch_size: int) -> list[int]:
    env_group_index = [-1] * batch_size
    for group_index, group in enumerate(groups):
        for env_index in group:
            env_group_index[env_index] = group_index
    return env_group_index


def create_workers(
    *,
    args: argparse.Namespace,
    env: BoatSimEnv,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    model_config: dict[str, int],
) -> list[PolicyWorker]:
    checkpoint_root = Path(args.checkpoint_dir)
    policy = BoatPolicy(
        grid_channels=env.grid_channels,
        state_dim=env.state_features,
        action_dim=env.action_space,
        hidden_size=model_config["hidden_size"],
        encoder_dim=model_config["encoder_dim"],
        architecture=model_config["architecture"],
        transformer_layers=model_config["transformer_layers"],
        transformer_heads=model_config["transformer_heads"],
    ).to(device)
    policy.prepare_for_device()
    optimizer, optimizer_name = create_optimizer(policy, args.learning_rate, device)
    return [
        PolicyWorker(
            model_index=0,
            population_size=1,
            env_start=0,
            env_stop=env.batch_size,
            checkpoint_dir=checkpoint_root,
            policy=policy,
            optimizer=optimizer,
            optimizer_name=optimizer_name,
            grad_scaler=create_grad_scaler(device, amp_enabled, amp_dtype),
            hidden=policy.initial_state(env.batch_size, device),
            episode_start=torch.ones(env.batch_size, dtype=torch.bool, device=device),
        )
    ]


def resume_workers(
    *,
    args: argparse.Namespace,
    workers: list[PolicyWorker],
    device: torch.device,
    expected_schema: dict[str, object],
    expected_model_config: dict[str, int],
) -> tuple[int, int, list[str], ChampionSnapshot | None]:
    checkpoint_paths: list[Path | None] = []
    seeded_from_single_checkpoint = False
    checkpoint_root = Path(args.checkpoint_dir)
    if args.resume_checkpoint:
        explicit_checkpoint = Path(args.resume_checkpoint)
        checkpoint_paths = [explicit_checkpoint for _ in workers]
        seeded_from_single_checkpoint = len(workers) > 1
    elif args.resume_latest:
        if len(workers) > 1:
            single_checkpoint = latest_checkpoint_in_dir(checkpoint_root)
            if single_checkpoint is not None:
                checkpoint_paths = [single_checkpoint for _ in workers]
                seeded_from_single_checkpoint = True
            else:
                population_checkpoint_paths = choose_population_resume_paths(workers)
                if population_checkpoint_paths is not None:
                    checkpoint_paths = population_checkpoint_paths
                else:
                    checkpoint_paths = [None for _ in workers]
        else:
            checkpoint_paths = [latest_checkpoint_in_dir(workers[0].checkpoint_dir)]
    else:
        checkpoint_paths = [None for _ in workers]

    resume_updates: set[int] = set()
    total_steps_set: set[int] = set()
    resumed_paths: list[str] = []
    resumed_best_worker: PolicyWorker | None = None
    resumed_best_distance: float | None = None
    for worker, checkpoint_path in zip(workers, checkpoint_paths):
        _, resume_update, total_steps, checkpoint_best_distance = maybe_resume_checkpoint(
            checkpoint_path,
            worker.policy,
            worker.optimizer,
            device,
            expected_schema=expected_schema,
            expected_model_config=expected_model_config,
        )
        worker.policy.prepare_for_device()
        if checkpoint_path is not None:
            resume_updates.add(resume_update)
            total_steps_set.add(total_steps)
            resumed_paths.append(str(checkpoint_path))
        if checkpoint_best_distance is not None:
            worker.best_episode_distance = checkpoint_best_distance
            if resumed_best_distance is None or checkpoint_best_distance > resumed_best_distance:
                resumed_best_distance = checkpoint_best_distance
                resumed_best_worker = worker

    if len(resume_updates) > 1 or len(total_steps_set) > 1:
        raise RuntimeError(
            "多模型 checkpoint 的 update/total_steps 不一致，无法一起继续训练。"
            "请删除不完整的 model_xx 子目录，或改用单模型最新 checkpoint 作为并行种子。"
        )

    resume_update = next(iter(resume_updates), 0)
    total_steps = next(iter(total_steps_set), 0)
    if seeded_from_single_checkpoint and resumed_paths:
        resumed_paths = [f"{resumed_paths[0]} -> all {len(workers)} models"]
    elif len(resumed_paths) > 1:
        unique_paths = list(dict.fromkeys(resumed_paths))
        if len(unique_paths) == 1:
            resumed_paths = [f"{unique_paths[0]} x{len(resumed_paths)}"]
    resumed_champion: ChampionSnapshot | None = None
    if resumed_best_worker is not None and resumed_best_distance is not None:
        resumed_champion = capture_champion_snapshot(
            resumed_best_worker,
            best_distance=resumed_best_distance,
            update=resume_update,
            total_steps=total_steps,
        )
    return resume_update, total_steps, resumed_paths, resumed_champion


def save_worker_checkpoints(
    *,
    workers: list[PolicyWorker],
    env_schema: dict[str, Any],
    model_config: dict[str, int],
    train_args: dict[str, Any],
    update: int,
    total_steps: int,
    interrupted: bool = False,
    champion_snapshot: ChampionSnapshot | None = None,
    prefer_champion: bool = False,
) -> list[Path]:
    checkpoint_root = checkpoint_root_dir(workers, train_args.get("checkpoint_dir"))
    checkpoint_path = latest_output_checkpoint_path(checkpoint_root)
    if prefer_champion and champion_snapshot is not None:
        schema = dict(env_schema)
        schema["model_config"] = dict(model_config)
        schema["model_index"] = int(champion_snapshot.model_index)
        schema["population_size"] = int(champion_snapshot.population_size)
        write_checkpoint_payload(
            checkpoint_path,
            model_state_dict=champion_snapshot.model_state_dict,
            optimizer_state_dict=champion_snapshot.optimizer_state_dict,
            schema=schema,
            train_args=train_args,
            runtime_state={
                "update": int(champion_snapshot.update),
                "total_steps": int(champion_snapshot.total_steps),
                "model_index": int(champion_snapshot.model_index),
                "population_size": int(champion_snapshot.population_size),
                "best_distance": float(champion_snapshot.best_distance),
                "interrupted": bool(interrupted),
            },
        )
    else:
        selected_worker, selected_distance = best_worker_with_distance(workers)
        if selected_worker is None:
            selected_worker = workers[0]
        write_checkpoint_payload(
            checkpoint_path,
            model_state_dict=selected_worker.policy.state_dict(),
            optimizer_state_dict=selected_worker.optimizer.state_dict(),
            schema=selected_worker.checkpoint_schema(env_schema, model_config),
            train_args=train_args,
            runtime_state={
                "update": int(update),
                "total_steps": int(total_steps),
                "model_index": int(selected_worker.model_index),
                "population_size": int(selected_worker.population_size),
                "best_distance": None if selected_distance is None else float(selected_distance),
                "interrupted": bool(interrupted),
            },
        )
    prune_checkpoint_tree(checkpoint_root, [checkpoint_path])
    return [checkpoint_path]


def aggregate_worker_metrics(worker_metrics: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    if not worker_metrics:
        return {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
        }
    total_weight = float(sum(max(1, weight) for weight, _ in worker_metrics))
    summary = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "valid_fraction": 0.0,
        "epochs_used": 0.0,
    }
    for weight, metrics in worker_metrics:
        scaled_weight = max(1.0, float(weight)) / total_weight
        summary["policy_loss"] += float(metrics.get("policy_loss", 0.0)) * scaled_weight
        summary["value_loss"] += float(metrics.get("value_loss", 0.0)) * scaled_weight
        summary["entropy"] += float(metrics.get("entropy", 0.0)) * scaled_weight
        summary["valid_fraction"] += float(metrics.get("valid_fraction", 1.0)) * scaled_weight
        summary["epochs_used"] += float(metrics.get("epochs_used", 0.0)) * scaled_weight
    return summary


def describe_best_worker(workers: list[PolicyWorker]) -> tuple[str, str]:
    best_worker, best_distance = best_worker_with_distance(workers)
    if best_worker is None or best_distance is None:
        return "-", "-"
    if best_worker.population_size <= 1:
        return "1/1", f"{best_distance:.3f}"
    return f"{best_worker.model_index + 1}/{best_worker.population_size}", f"{best_distance:.3f}"


def best_worker_for_inheritance(workers: list[PolicyWorker]) -> PolicyWorker | None:
    best_worker, _ = best_worker_with_distance(workers)
    return best_worker


def inherit_best_worker(workers: list[PolicyWorker]) -> str | None:
    if len(workers) <= 1:
        return None
    best_worker = best_worker_for_inheritance(workers)
    if best_worker is None:
        return None
    best_policy_state = {
        key: value.detach().clone()
        for key, value in best_worker.policy.state_dict().items()
    }
    best_optimizer_state = copy.deepcopy(best_worker.optimizer.state_dict())
    best_scaler_state = (
        None
        if best_worker.grad_scaler is None
        else copy.deepcopy(best_worker.grad_scaler.state_dict())
    )
    for worker in workers:
        if worker is best_worker:
            continue
        worker.policy.load_state_dict(best_policy_state)
        worker.policy.prepare_for_device()
        worker.optimizer.load_state_dict(copy.deepcopy(best_optimizer_state))
        if worker.grad_scaler is not None and best_scaler_state is not None:
            worker.grad_scaler.load_state_dict(copy.deepcopy(best_scaler_state))
        worker.best_episode_distance = None
        worker.completed_episodes = 0
    return f"{best_worker.model_index + 1}/{best_worker.population_size}"


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    amp_enabled = device.type == "cuda" if args.amp is None else bool(args.amp and device.type == "cuda")
    amp_dtype = resolve_amp_dtype(device, amp_enabled)
    configure_torch_runtime(device)
    stop_request_path = Path(args.stop_request_path) if args.stop_request_path else None
    if stop_request_path is not None:
        stop_request_path.parent.mkdir(parents=True, exist_ok=True)
        if stop_request_path.exists():
            stop_request_path.unlink()
    stop_requested = False

    def request_stop(_signum: int, _frame: object | None) -> None:
        nonlocal stop_requested
        stop_requested = True

    for signal_name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, signal_name):
            signal.signal(getattr(signal, signal_name), request_stop)

    def should_stop() -> bool:
        return stop_requested or (stop_request_path is not None and stop_request_path.exists())

    workbench_base_url = args.workbench_url.rstrip("/") if args.workbench_url else None
    env = BoatSimEnv(track_path=args.track, net_profile_path=args.net_profile, host=args.host, port=args.port)
    if workbench_base_url:
        env.client.set_preview_target(f"{workbench_base_url}/api/simulator-preview", 33)
    obs_batch = env.reset()
    preview_env_index = max(0, min(args.live_preview_env_index, env.batch_size - 1))
    live_preview = LivePreviewWriter(
        output_path=args.live_preview_path,
        interval_seconds=args.live_preview_interval,
        track_meta=env.client.get_track_meta()["track"],
        env_index=preview_env_index,
        publish_url=None if not workbench_base_url else f"{workbench_base_url}/api/live-preview",
    )
    replay_recorder = ReplayRecorder(
        output_path=args.replay_path,
        track_meta=live_preview.track_meta,
        env_index=preview_env_index,
        every_updates=args.replay_every_updates,
        publish_url=None if not workbench_base_url else f"{workbench_base_url}/api/replay",
    )
    model_config = resolve_model_config(
        {
            "hidden_size": args.hidden_size,
            "encoder_dim": args.encoder_dim,
        }
    )
    workers = create_workers(
        args=args,
        env=env,
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
        model_config=model_config,
    )
    rollout_storage_device, rollout_storage_pin_memory = choose_rollout_storage_device(device)
    resolved_rollout_steps = choose_rollout_steps(args.rollout_steps, env.batch_size, len(workers))
    resolved_min_rollout_steps = choose_min_rollout_steps(resolved_rollout_steps, len(workers))
    rollout_break_active_fraction = choose_rollout_break_active_fraction(len(workers))
    resolved_train_args = vars(args).copy()
    resolved_train_args["rollout_steps"] = resolved_rollout_steps
    resolved_train_args["min_rollout_steps"] = resolved_min_rollout_steps
    resolved_train_args["rollout_break_active_fraction"] = rollout_break_active_fraction
    resolved_train_args["amp_mode"] = describe_amp_mode(device, amp_enabled, amp_dtype)
    cohort_groups = build_cohort_groups(workers)
    env_group_index = build_env_group_index(cohort_groups, env.batch_size)
    preview_group_index = env_group_index[preview_env_index] if 0 <= preview_env_index < len(env_group_index) else -1
    tracked_population_envs = (
        list(cohort_groups[preview_group_index])
        if 0 <= preview_group_index < len(cohort_groups)
        else [worker.env_start for worker in workers]
    )
    preview_worker = next(worker for worker in workers if worker.env_start <= preview_env_index < worker.env_stop)
    env_to_worker = [
        next(worker for worker in workers if worker.env_start <= env_index < worker.env_stop)
        for env_index in range(env.batch_size)
    ]

    resume_update, resumed_total_steps, resumed_paths, champion_snapshot = resume_workers(
        args=args,
        workers=workers,
        device=device,
        expected_schema=env.schema,
        expected_model_config=model_config,
    )
    print(f"policy_action_masks={env.action_masks}")
    optimizer_names = sorted({worker.optimizer_name for worker in workers})
    print(
        f"optimizers={','.join(optimizer_names)} amp={describe_amp_mode(device, amp_enabled, amp_dtype)} "
        f"device={device} batch_envs={env.batch_size} model_config={model_config} "
        f"rollout_storage={rollout_storage_device.type}{'_pinned' if rollout_storage_pin_memory else ''} "
        f"rollout_steps={resolved_rollout_steps} min_rollout_steps={resolved_min_rollout_steps} "
        f"ppo_epochs={args.ppo_epochs}"
    )
    if resumed_paths:
        print(f"resumed checkpoints={'; '.join(resumed_paths)} update={resume_update} total_steps={resumed_total_steps}")
    if champion_snapshot is not None:
        print(f"resumed best_distance={champion_snapshot.best_distance:.3f}")

    config = PPOConfig(
        rollout_steps=resolved_rollout_steps,
        ppo_epochs=args.ppo_epochs,
        envs_per_batch=max(0, min(args.envs_per_batch, env.batch_size)) if args.envs_per_batch > 0 else env.batch_size,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
    )

    transfer_stream = create_transfer_stream(device)
    obs = start_move_obs_to_device(obs_batch.obs, device, transfer_stream)
    episode_returns = torch.zeros(env.batch_size, dtype=torch.float32)
    episode_best_distances = [0.0 for _ in range(env.batch_size)]
    update_episode_best_distances(episode_best_distances, obs_batch.infos)
    waiting_reset = torch.zeros(env.batch_size, dtype=torch.bool)
    total_steps = resumed_total_steps
    total_steps_since_log = 0
    last_log = time.time()
    last_steps_per_second: float | None = None
    latest_timing_snapshot: dict[str, float] | None = None
    timing_sums_since_log: defaultdict[str, float] = defaultdict(float)
    updates_since_log = 0
    ended_episodes_since_log = 0
    last_completed_update = resume_update
    final_update_target = resume_update + args.updates
    storages = {
        worker.model_index: RolloutStorage(
            rollout_steps=config.rollout_steps,
            num_envs=worker.env_count,
            grid_shape=(env.grid_channels, env.grid_height, env.grid_width),
            state_dim=env.state_features,
            hidden_size=worker.policy.hidden_size,
            device=rollout_storage_device,
            pin_memory=rollout_storage_pin_memory,
        )
        for worker in workers
    }
    if rollout_storage_pin_memory and not all(storage.pin_memory for storage in storages.values()):
        print("rollout_storage pin_memory=off (fallback)")

    try:
        for update in range(resume_update + 1, final_update_target + 1):
            if should_stop():
                break
            update_started_at = time.perf_counter()
            update_timings: defaultdict[str, float] = defaultdict(float)
            rollout_steps_used = 0
            rollout_break_triggered = False
            replay_recorder.maybe_arm(update)
            for worker in workers:
                storages[worker.model_index].set_initial_hidden(worker.hidden)
            update_timings["policy_act_calls"] = 0.0
            update_timings["policy_act_max_seconds"] = 0.0

            for step in range(config.rollout_steps):
                if should_stop():
                    break
                rollout_steps_used = step + 1
                waiting_before_step = waiting_reset.clone()
                action_indices = torch.empty(env.batch_size, dtype=torch.long, device=device)
                worker_step_outputs: list[
                    tuple[
                        PolicyWorker,
                        dict[str, torch.Tensor],
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        tuple[torch.Tensor, torch.Tensor],
                    ]
                ] = []

                stage_started_at = time.perf_counter()
                wait_for_transfer_stream(device, transfer_stream)
                with torch.inference_mode():
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        for worker in workers:
                            worker_obs = worker.slice_obs(obs)
                            actions, logprobs, values, _, next_hidden = worker.policy.act(
                                worker_obs["grid"],
                                worker_obs["state"],
                                worker.hidden,
                                worker.episode_start,
                            )
                            action_indices[worker.env_start : worker.env_stop] = actions
                            worker_step_outputs.append(
                                (
                                    worker,
                                    worker_obs,
                                    actions,
                                    logprobs.float(),
                                    values.float(),
                                    next_hidden,
                                )
                            )
                actions_cpu = action_indices.cpu()
                if waiting_before_step.any():
                    actions_cpu[waiting_before_step] = 0
                act_elapsed = time.perf_counter() - stage_started_at
                update_timings["policy_act_seconds"] += act_elapsed
                update_timings["policy_act_calls"] += 1.0
                update_timings["policy_act_max_seconds"] = max(update_timings["policy_act_max_seconds"], act_elapsed)
                preview_action_index = int(actions_cpu[preview_env_index].item())
                preview_action_mask = env.action_mask_for_index(preview_action_index)

                stage_started_at = time.perf_counter()
                step_batch = env.step(actions_cpu.tolist())
                update_timings["env_step_seconds"] += time.perf_counter() - stage_started_at
                update_timings["env_rpc_seconds"] += step_batch.timings.get("rpc_seconds", 0.0)
                update_timings["env_convert_seconds"] += step_batch.timings.get("convert_seconds", 0.0)
                next_obs = step_batch.obs
                rewards = step_batch.rewards
                dones = step_batch.dones
                rewards_storage = rewards.to(
                    rollout_storage_device,
                    non_blocking=rollout_storage_device.type == "cuda" and rewards.is_pinned(),
                )
                dones_storage = dones.to(
                    rollout_storage_device,
                    non_blocking=rollout_storage_device.type == "cuda" and dones.is_pinned(),
                )
                valid_storage = (~waiting_before_step).to(
                    rollout_storage_device,
                    non_blocking=rollout_storage_device.type == "cuda" and rewards.is_pinned(),
                )
                preview_reward = float(rewards[preview_env_index].item())
                preview_done = bool(dones[preview_env_index].item())
                preview_info_raw = step_batch.infos[preview_env_index]
                preview_terminal_reason = preview_info_raw.get("terminal_reason") if preview_done else None
                should_publish_preview = live_preview.should_publish()
                should_record_replay_step = replay_recorder.recording
                preview_step_obs = (
                    extract_single_env_obs(next_obs, preview_env_index)
                    if should_publish_preview or should_record_replay_step
                    else None
                )
                current_infos = list(step_batch.infos) if should_publish_preview else None

                stage_started_at = time.perf_counter()
                for worker, worker_obs, actions, logprobs, values, next_hidden in worker_step_outputs:
                    worker_rewards = worker.slice_tensor(rewards_storage)
                    worker_dones = worker.slice_tensor(dones_storage)
                    storages[worker.model_index].add(
                        step=step,
                        obs=worker_obs,
                        actions=actions,
                        logprobs=logprobs,
                        values=values,
                        rewards=worker_rewards,
                        dones=worker_dones,
                        valid=worker.slice_tensor(valid_storage),
                        episode_starts=worker.episode_start,
                    )
                    worker.hidden = next_hidden
                update_timings["storage_add_seconds"] += time.perf_counter() - stage_started_at

                episode_returns += rewards
                total_steps += env.batch_size
                total_steps_since_log += env.batch_size
                preview_episode_return = float(episode_returns[preview_env_index].item())

                stage_started_at = time.perf_counter()
                if should_record_replay_step and preview_step_obs is not None:
                    replay_recorder.record_step(
                        obs=preview_step_obs,
                        info=dict(preview_info_raw),
                        reward=preview_reward,
                        done=preview_done,
                        action_index=preview_action_index,
                        action_mask=preview_action_mask,
                        update=update,
                        global_step=total_steps,
                        episode_return=preview_episode_return,
                    )
                update_timings["replay_record_seconds"] += time.perf_counter() - stage_started_at

                update_episode_best_distances(episode_best_distances, step_batch.infos)
                newly_finished = (~waiting_before_step) & dones
                if newly_finished.any():
                    waiting_reset |= newly_finished
                    for env_index, done in enumerate(newly_finished.tolist()):
                        if not done:
                            continue
                        worker = env_to_worker[env_index]
                        episode_best_distance = float(episode_best_distances[env_index])
                        worker.note_episode_distance(episode_best_distance)
                        if champion_snapshot is None or episode_best_distance > champion_snapshot.best_distance:
                            champion_snapshot = capture_champion_snapshot(
                                worker,
                                best_distance=episode_best_distance,
                                update=last_completed_update,
                                total_steps=total_steps,
                            )
                        ended_episodes_since_log += 1

                reset_mask = torch.zeros_like(waiting_reset)
                for group in cohort_groups:
                    group_done = True
                    for env_index in group:
                        if not bool(waiting_reset[env_index].item()):
                            group_done = False
                            break
                    if group_done:
                        reset_mask[group] = True

                live_preview_obs = preview_step_obs if should_publish_preview else None
                live_preview_info = dict(preview_info_raw) if should_publish_preview else None
                live_preview_done = preview_done and not bool(reset_mask[preview_env_index].item())
                next_episode_start_cpu = waiting_reset.clone()

                if reset_mask.any():
                    stage_started_at = time.perf_counter()
                    reset_batch = env.reset(reset_mask.tolist())
                    update_timings["env_reset_seconds"] += time.perf_counter() - stage_started_at
                    update_timings["reset_rpc_seconds"] += reset_batch.timings.get("rpc_seconds", 0.0)
                    update_timings["reset_convert_seconds"] += reset_batch.timings.get("convert_seconds", 0.0)
                    next_obs["grid"][reset_mask] = reset_batch.obs["grid"][reset_mask]
                    next_obs["state"][reset_mask] = reset_batch.obs["state"][reset_mask]
                    if current_infos is not None:
                        for env_index, done in enumerate(reset_mask.tolist()):
                            if done:
                                current_infos[env_index] = reset_batch.infos[env_index]
                    reset_episode_best_distances(episode_best_distances, reset_batch.infos, reset_mask)
                    waiting_reset[reset_mask] = False
                    next_episode_start_cpu = waiting_reset.clone()
                    next_episode_start_cpu[reset_mask] = True
                    for env_index, done in enumerate(reset_mask.tolist()):
                        if done:
                            episode_returns[env_index] = 0.0
                    if bool(reset_mask[preview_env_index].item()):
                        if should_publish_preview:
                            live_preview_info = dict(reset_batch.infos[preview_env_index])
                            if preview_terminal_reason is not None:
                                live_preview_info["last_terminal_reason"] = preview_terminal_reason
                            live_preview_obs = extract_single_env_obs(reset_batch.obs, preview_env_index)
                        live_preview_done = False
                        stage_started_at = time.perf_counter()
                        if replay_recorder.armed:
                            replay_recorder.start_episode(
                                obs=extract_single_env_obs(reset_batch.obs, preview_env_index),
                                info=dict(reset_batch.infos[preview_env_index]),
                                update=update,
                                global_step=total_steps,
                                model_index=preview_worker.model_index,
                                population_size=preview_worker.population_size,
                            )
                        update_timings["replay_start_seconds"] += time.perf_counter() - stage_started_at

                next_episode_start_device = next_episode_start_cpu.to(
                    device,
                    non_blocking=device.type == "cuda" and dones.is_pinned(),
                )
                for worker in workers:
                    worker_episode_start = worker.slice_tensor(next_episode_start_device)
                    worker.hidden = worker.policy.mask_hidden(worker.hidden, worker_episode_start)
                    worker.episode_start = worker_episode_start
                obs = start_move_obs_to_device(next_obs, device, transfer_stream)
                stage_started_at = time.perf_counter()
                if should_publish_preview and live_preview_obs is not None and live_preview_info is not None and current_infos is not None:
                    population_preview = build_population_preview(
                        tracked_population_envs,
                        current_infos,
                        actions_cpu,
                        env_to_worker,
                        env,
                        waiting_reset,
                    )
                    map_population_preview = build_map_population_preview(
                        current_infos,
                        actions_cpu,
                        env_to_worker,
                        env,
                        waiting_reset,
                    )
                    live_preview.publish(
                        obs=live_preview_obs,
                        info=live_preview_info,
                        reward=preview_reward,
                        done=live_preview_done,
                        action_index=preview_action_index,
                        action_mask=preview_action_mask,
                        update=update,
                        global_step=total_steps,
                        episode_return=float(episode_returns[preview_env_index].item()),
                        steps_per_second=last_steps_per_second,
                        population=population_preview,
                        map_population=map_population_preview,
                        model_index=preview_worker.model_index,
                        population_size=preview_worker.population_size,
                        terminal_reason=preview_terminal_reason,
                    )
                update_timings["live_preview_seconds"] += time.perf_counter() - stage_started_at
                active_fraction = float((~waiting_reset).sum().item()) / float(max(1, env.batch_size))
                update_timings["active_fraction"] = active_fraction
                if (
                    config.rollout_steps > resolved_min_rollout_steps
                    and rollout_steps_used >= resolved_min_rollout_steps
                    and active_fraction <= rollout_break_active_fraction
                ):
                    rollout_break_triggered = True
                    break

            if should_stop():
                break

            worker_metrics: list[tuple[int, dict[str, float]]] = []
            stage_started_at = time.perf_counter()
            for worker in workers:
                value_started_at = time.perf_counter()
                with torch.inference_mode():
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                        last_values, _ = worker.policy.value_only(
                            obs["grid"][worker.env_start : worker.env_stop],
                            obs["state"][worker.env_start : worker.env_stop],
                            worker.hidden,
                            worker.episode_start,
                        )
                last_values = last_values.float()
                update_timings["value_seconds"] += time.perf_counter() - value_started_at

                metrics = ppo_update(
                    worker.policy,
                    worker.optimizer,
                    storages[worker.model_index],
                    last_values,
                    config,
                    device,
                    grad_scaler=worker.grad_scaler,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                worker_metrics.append((worker.env_count, metrics))
                update_timings["ppo_transfer_seconds"] += float(metrics.get("timing_transfer_seconds", 0.0))
                update_timings["ppo_eval_seconds"] += float(metrics.get("timing_eval_seconds", 0.0))
                update_timings["ppo_backward_seconds"] += float(metrics.get("timing_backward_seconds", 0.0))
                update_timings["ppo_step_seconds"] += float(metrics.get("timing_step_seconds", 0.0))
            metrics = aggregate_worker_metrics(worker_metrics)
            metrics["rollout_steps_used"] = float(rollout_steps_used)
            metrics["rollout_break_triggered"] = 1.0 if rollout_break_triggered else 0.0
            if update_timings["policy_act_calls"] > 0:
                update_timings["policy_act_step_seconds"] = (
                    update_timings["policy_act_seconds"] / update_timings["policy_act_calls"]
                )
            update_timings["ppo_seconds"] += time.perf_counter() - stage_started_at
            update_timings["update_seconds"] += time.perf_counter() - update_started_at
            latest_timing_snapshot = dict(update_timings)
            updates_since_log += 1
            last_completed_update = update
            for key, value in update_timings.items():
                timing_sums_since_log[key] += value
            champion_snapshot = update_champion_snapshot(
                champion_snapshot,
                workers,
                update=update,
                total_steps=total_steps,
            )
            inherit_best_worker(workers)

            now = time.time()
            if now - last_log >= 1.0 or update == 1:
                steps_per_second = total_steps_since_log / max(1.0e-6, now - last_log)
                last_steps_per_second = steps_per_second
                average_timings = {
                    key: value / max(1, updates_since_log)
                    for key, value in timing_sums_since_log.items()
                }
                _, best_worker_distance = describe_best_worker(workers)
                print(
                    f"update={update} total_steps={total_steps} batch_envs={env.batch_size} "
                    f"policy_loss={metrics['policy_loss']:.4f} value_loss={metrics['value_loss']:.4f} "
                    f"entropy={metrics['entropy']:.4f} steps_per_second={steps_per_second:.1f} "
                    f"rollout={int(round(metrics.get('rollout_steps_used', config.rollout_steps)))}/{config.rollout_steps} "
                    f"ppo_ep={int(round(metrics.get('epochs_used', args.ppo_epochs)))} "
                    f"valid={metrics.get('valid_fraction', 1.0) * 100.0:.1f}% "
                    f"episodes={ended_episodes_since_log} "
                    f"best_distance={best_worker_distance} "
                    f"timings=\"{format_timing_summary(average_timings)}\""
                )
                total_steps_since_log = 0
                last_log = now
                updates_since_log = 0
                ended_episodes_since_log = 0
                timing_sums_since_log.clear()

            if update % args.save_every == 0 or update == final_update_target:
                stage_started_at = time.perf_counter()
                checkpoint_paths = save_worker_checkpoints(
                    workers=workers,
                    env_schema=env.schema,
                    model_config=model_config,
                    train_args=resolved_train_args,
                    update=update,
                    total_steps=total_steps,
                    champion_snapshot=champion_snapshot,
                    prefer_champion=True,
                )
                checkpoint_seconds = time.perf_counter() - stage_started_at
                latest_timing_snapshot = dict(latest_timing_snapshot or {})
                latest_timing_snapshot["checkpoint_seconds"] = checkpoint_seconds
                print(f"saved best-so-far checkpoint to {checkpoint_paths[0]}")
        if last_completed_update >= final_update_target and not should_stop():
            final_paths = save_worker_checkpoints(
                workers=workers,
                env_schema=env.schema,
                model_config=model_config,
                train_args=resolved_train_args,
                update=last_completed_update,
                total_steps=total_steps,
                champion_snapshot=champion_snapshot,
                prefer_champion=True,
            )
            print(f"saved best checkpoint to {final_paths[0]}")
        if should_stop():
            checkpoint_paths = save_worker_checkpoints(
                workers=workers,
                env_schema=env.schema,
                model_config=model_config,
                train_args=resolved_train_args,
                update=last_completed_update,
                total_steps=total_steps,
                interrupted=True,
                champion_snapshot=champion_snapshot,
                prefer_champion=True,
            )
            print(
                f"saved interrupted best checkpoint to {checkpoint_paths[0]} "
                f"resume_update={last_completed_update} total_steps={total_steps}"
            )
    finally:
        env.close()
        live_preview.close()
        replay_recorder.close()
        if stop_request_path is not None and stop_request_path.exists():
            stop_request_path.unlink()


if __name__ == "__main__":
    main()
