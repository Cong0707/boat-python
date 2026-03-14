from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import signal
import time

import torch

from boat_train.env import BoatSimEnv
from boat_train.live_preview import LivePreviewWriter, ReplayRecorder
from boat_train.model import BoatPolicy
from boat_train.recurrent_ppo import PPOConfig, RolloutStorage, ppo_update, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a PPO+LSTM policy for the boat simulator.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=45999)
    parser.add_argument("--track", default="examples/oval_track.json")
    parser.add_argument("--net-profile", default="examples/net_profile_low_latency.json")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--envs-per-batch", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--live-preview-path", default="artifacts/live_preview.json")
    parser.add_argument("--live-preview-interval", type=float, default=0.033)
    parser.add_argument("--live-preview-env-index", type=int, default=0)
    parser.add_argument("--replay-path", default="artifacts/live_replay.json")
    parser.add_argument("--replay-every-updates", type=int, default=50)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume-checkpoint")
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
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def create_optimizer(policy: BoatPolicy, learning_rate: float, device: torch.device) -> tuple[torch.optim.Optimizer, str]:
    if device.type == "cuda":
        try:
            return torch.optim.Adam(policy.parameters(), lr=learning_rate, fused=True), "adam_fused"
        except (TypeError, RuntimeError):
            pass
    return torch.optim.Adam(policy.parameters(), lr=learning_rate), "adam"


def move_obs_to_device(obs: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    non_blocking = device.type == "cuda" and obs["grid"].is_pinned()
    return {
        "grid": obs["grid"].to(device, non_blocking=non_blocking),
        "state": obs["state"].to(device, non_blocking=non_blocking),
    }


def maybe_resume_checkpoint(
    resume_checkpoint: str | None,
    policy: BoatPolicy,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    expected_schema: dict[str, object] | None = None,
) -> tuple[dict[str, object] | None, int, int]:
    if not resume_checkpoint:
        return None, 0, 0
    checkpoint_path = Path(resume_checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if expected_schema is not None:
        checkpoint_schema = checkpoint.get("schema") or {}
        mismatches: list[str] = []
        for key in ("grid_channels", "grid_size", "state_features", "action_space"):
            expected_value = expected_schema.get(key)
            actual_value = checkpoint_schema.get(key)
            if expected_value is None or actual_value is None:
                continue
            if int(actual_value) != int(expected_value):
                mismatches.append(f"{key}: checkpoint={actual_value}, current={expected_value}")
        if mismatches:
            raise RuntimeError(
                "checkpoint 与当前模拟器结构不兼容，通常是赛道观测或奖励机制已重写。"
                "请关闭“从目录中的最新 checkpoint 继续”，或使用新的权重目录。"
                f"差异：{'；'.join(mismatches)}"
            )
    policy.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    runtime_state = checkpoint.get("runtime_state") or {}
    resume_update = max(0, int(runtime_state.get("update", 0)))
    total_steps = max(0, int(runtime_state.get("total_steps", 0)))
    return checkpoint, resume_update, total_steps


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


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    amp_enabled = device.type == "cuda" if args.amp is None else bool(args.amp and device.type == "cuda")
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

    env = BoatSimEnv(track_path=args.track, net_profile_path=args.net_profile, host=args.host, port=args.port)
    obs_batch = env.reset()
    preview_env_index = max(0, min(args.live_preview_env_index, env.batch_size - 1))
    workbench_base_url = args.workbench_url.rstrip("/") if args.workbench_url else None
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
    print(f"policy_action_masks={env.action_masks}")

    policy = BoatPolicy(
        grid_channels=env.grid_channels,
        state_dim=env.state_features,
        action_dim=env.action_space,
    ).to(device)
    optimizer, optimizer_name = create_optimizer(policy, args.learning_rate, device)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:
        grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    _, resume_update, resumed_total_steps = maybe_resume_checkpoint(
        args.resume_checkpoint,
        policy,
        optimizer,
        device,
        expected_schema=env.schema,
    )
    policy.prepare_for_device()
    print(f"optimizer={optimizer_name} amp={'on' if amp_enabled else 'off'} device={device}")
    if args.resume_checkpoint:
        print(
            f"resumed checkpoint={args.resume_checkpoint} update={resume_update} total_steps={resumed_total_steps}"
        )
    config = PPOConfig(
        rollout_steps=args.rollout_steps,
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

    obs = move_obs_to_device(obs_batch.obs, device)
    hidden = policy.initial_state(env.batch_size, device)
    episode_start = torch.ones(env.batch_size, dtype=torch.bool, device=device)
    episode_returns = torch.zeros(env.batch_size, dtype=torch.float32)
    total_steps = resumed_total_steps
    total_steps_since_log = 0
    last_log = time.time()
    last_steps_per_second: float | None = None
    latest_timing_snapshot: dict[str, float] | None = None
    timing_sums_since_log: defaultdict[str, float] = defaultdict(float)
    updates_since_log = 0
    last_completed_update = resume_update
    final_update_target = resume_update + args.updates
    interrupted_checkpoint_path = Path(args.checkpoint_dir) / "boat_policy_interrupted.pt"

    try:
        for update in range(resume_update + 1, final_update_target + 1):
            if should_stop():
                break
            update_started_at = time.perf_counter()
            update_timings: defaultdict[str, float] = defaultdict(float)
            replay_recorder.maybe_arm(update)
            storage = RolloutStorage(
                rollout_steps=config.rollout_steps,
                num_envs=env.batch_size,
                grid_shape=(env.grid_channels, env.grid_size, env.grid_size),
                state_dim=env.state_features,
                hidden_size=policy.hidden_size,
                device=device,
            )
            storage.set_initial_hidden(hidden)
            update_timings["policy_act_calls"] = 0.0
            update_timings["policy_act_max_seconds"] = 0.0

            for step in range(config.rollout_steps):
                if should_stop():
                    break
                stage_started_at = time.perf_counter()
                with torch.inference_mode():
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                        actions, logprobs, values, _, hidden = policy.act(
                            obs["grid"],
                            obs["state"],
                            hidden,
                            episode_start,
                        )
                logprobs = logprobs.float()
                values = values.float()
                actions_cpu = actions.cpu()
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
                rewards_device = rewards.to(device, non_blocking=device.type == "cuda" and rewards.is_pinned())
                dones_device = dones.to(device, non_blocking=device.type == "cuda" and dones.is_pinned())
                preview_reward = float(rewards[preview_env_index].item())
                preview_done = bool(dones[preview_env_index].item())
                preview_info = dict(step_batch.infos[preview_env_index])
                preview_step_obs = {
                    "grid": next_obs["grid"].clone(),
                    "state": next_obs["state"].clone(),
                }
                preview_terminal_reason = preview_info.get("terminal_reason") if preview_done else None

                stage_started_at = time.perf_counter()
                storage.add(
                    step=step,
                    obs=obs,
                    actions=actions,
                    logprobs=logprobs,
                    values=values,
                    rewards=rewards_device,
                    dones=dones_device,
                    episode_starts=episode_start,
                )
                update_timings["storage_add_seconds"] += time.perf_counter() - stage_started_at

                episode_returns += rewards
                total_steps += env.batch_size
                total_steps_since_log += env.batch_size
                preview_episode_return = float(episode_returns[preview_env_index].item())

                stage_started_at = time.perf_counter()
                replay_recorder.record_step(
                    obs=preview_step_obs,
                    info=preview_info,
                    reward=preview_reward,
                    done=preview_done,
                    action_index=preview_action_index,
                    action_mask=preview_action_mask,
                    update=update,
                    global_step=total_steps,
                    episode_return=preview_episode_return,
                )
                update_timings["replay_record_seconds"] += time.perf_counter() - stage_started_at

                if dones.any():
                    stage_started_at = time.perf_counter()
                    reset_batch = env.reset(dones.tolist())
                    update_timings["env_reset_seconds"] += time.perf_counter() - stage_started_at
                    update_timings["reset_rpc_seconds"] += reset_batch.timings.get("rpc_seconds", 0.0)
                    update_timings["reset_convert_seconds"] += reset_batch.timings.get("convert_seconds", 0.0)
                    next_obs["grid"][dones] = reset_batch.obs["grid"][dones]
                    next_obs["state"][dones] = reset_batch.obs["state"][dones]
                    for env_index, done in enumerate(dones.tolist()):
                        if done:
                            info = step_batch.infos[env_index]
                            print(
                                f"episode_end env={env_index} return={episode_returns[env_index].item():.3f} "
                                f"reason={info.get('terminal_reason', 'unknown')}"
                            )
                            episode_returns[env_index] = 0.0
                    if preview_done:
                        preview_info = dict(reset_batch.infos[preview_env_index])
                        preview_info["last_terminal_reason"] = preview_terminal_reason
                        stage_started_at = time.perf_counter()
                        replay_recorder.start_episode(
                            obs=reset_batch.obs,
                            info=preview_info,
                            update=update,
                            global_step=total_steps,
                        )
                        update_timings["replay_start_seconds"] += time.perf_counter() - stage_started_at

                hidden = policy.mask_hidden(hidden, dones_device)
                episode_start = dones_device
                obs = move_obs_to_device(next_obs, device)

                stage_started_at = time.perf_counter()
                live_preview.publish(
                    obs=next_obs,
                    info=preview_info,
                    reward=preview_reward,
                    done=preview_done,
                    action_index=preview_action_index,
                    action_mask=preview_action_mask,
                    update=update,
                    global_step=total_steps,
                    episode_return=float(episode_returns[preview_env_index].item()),
                    steps_per_second=last_steps_per_second,
                    timings=latest_timing_snapshot,
                    terminal_reason=preview_terminal_reason,
                )
                update_timings["live_preview_seconds"] += time.perf_counter() - stage_started_at

            if should_stop():
                break

            stage_started_at = time.perf_counter()
            with torch.inference_mode():
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    last_values, _ = policy.value_only(
                        obs["grid"],
                        obs["state"],
                        hidden,
                        episode_start,
                    )
            last_values = last_values.float()
            update_timings["value_seconds"] += time.perf_counter() - stage_started_at

            stage_started_at = time.perf_counter()
            metrics = ppo_update(
                policy,
                optimizer,
                storage,
                last_values,
                config,
                device,
                grad_scaler=grad_scaler,
                amp_enabled=amp_enabled,
            )
            if update_timings["policy_act_calls"] > 0:
                update_timings["policy_act_step_seconds"] = (
                    update_timings["policy_act_seconds"] / update_timings["policy_act_calls"]
                )
            update_timings["ppo_seconds"] += time.perf_counter() - stage_started_at
            update_timings["ppo_transfer_seconds"] += float(metrics.get("timing_transfer_seconds", 0.0))
            update_timings["ppo_eval_seconds"] += float(metrics.get("timing_eval_seconds", 0.0))
            update_timings["ppo_backward_seconds"] += float(metrics.get("timing_backward_seconds", 0.0))
            update_timings["ppo_step_seconds"] += float(metrics.get("timing_step_seconds", 0.0))
            update_timings["update_seconds"] += time.perf_counter() - update_started_at
            latest_timing_snapshot = dict(update_timings)
            updates_since_log += 1
            last_completed_update = update
            for key, value in update_timings.items():
                timing_sums_since_log[key] += value

            now = time.time()
            if now - last_log >= 1.0 or update == 1:
                steps_per_second = total_steps_since_log / max(1.0e-6, now - last_log)
                last_steps_per_second = steps_per_second
                average_timings = {
                    key: value / max(1, updates_since_log)
                    for key, value in timing_sums_since_log.items()
                }
                print(
                    f"update={update} total_steps={total_steps} "
                    f"policy_loss={metrics['policy_loss']:.4f} value_loss={metrics['value_loss']:.4f} "
                    f"entropy={metrics['entropy']:.4f} steps_per_second={steps_per_second:.1f} "
                    f"timings=\"{format_timing_summary(average_timings)}\""
                )
                total_steps_since_log = 0
                last_log = now
                updates_since_log = 0
                timing_sums_since_log.clear()

            if update % args.save_every == 0 or update == final_update_target:
                stage_started_at = time.perf_counter()
                checkpoint_path = Path(args.checkpoint_dir) / f"boat_policy_{update:06d}.pt"
                save_checkpoint(
                    checkpoint_path,
                    policy,
                    optimizer,
                    env.schema,
                    vars(args),
                    runtime_state={"update": update, "total_steps": total_steps},
                )
                checkpoint_seconds = time.perf_counter() - stage_started_at
                latest_timing_snapshot = dict(latest_timing_snapshot or {})
                latest_timing_snapshot["checkpoint_seconds"] = checkpoint_seconds
                print(f"saved checkpoint to {checkpoint_path}")
        if should_stop():
            save_checkpoint(
                interrupted_checkpoint_path,
                policy,
                optimizer,
                env.schema,
                vars(args),
                runtime_state={"update": last_completed_update, "total_steps": total_steps},
            )
            print(
                f"saved interrupted checkpoint to {interrupted_checkpoint_path} "
                f"resume_update={last_completed_update} total_steps={total_steps}"
            )
    finally:
        env.close()
        if stop_request_path is not None and stop_request_path.exists():
            stop_request_path.unlink()


if __name__ == "__main__":
    main()
