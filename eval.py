from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from boat_train.env import BoatSimEnv
from boat_train.model import BoatPolicy, checkpoint_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained boat policy.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--track", default="examples/oval_track.json")
    parser.add_argument("--net-profile", default="examples/net_profile_low_latency.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=45999)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--record-path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    checkpoint_schema = checkpoint.get("schema") or {}
    checkpoint_action_masks = checkpoint_schema.get("action_masks")

    env = BoatSimEnv(track_path=args.track, net_profile_path=args.net_profile, host=args.host, port=args.port)
    obs_batch = env.reset()
    for key in ("grid_channels", "state_features"):
        expected = env.schema.get(key)
        actual = checkpoint_schema.get(key)
        if actual is None or expected is None:
            continue
        if int(actual) != int(expected):
            raise RuntimeError(
                f"Checkpoint 与当前模拟器结构不兼容：{key} checkpoint={actual}, current={expected}"
            )
    model_config = checkpoint_model_config(checkpoint_schema)
    policy = BoatPolicy(
        grid_channels=env.grid_channels,
        state_dim=env.state_features,
        action_dim=int(checkpoint_schema.get("action_space", env.action_space)),
        hidden_size=model_config["hidden_size"],
        encoder_dim=model_config["encoder_dim"],
        architecture=model_config["architecture"],
        transformer_layers=model_config["transformer_layers"],
        transformer_heads=model_config["transformer_heads"],
    ).to(device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.prepare_for_device()
    policy.eval()
    action_masks = [int(value) for value in checkpoint_action_masks] if checkpoint_action_masks else list(env.action_masks)
    if len(action_masks) != policy.action_dim:
        raise RuntimeError(
            f"Checkpoint action mask count {len(action_masks)} does not match policy head size {policy.action_dim}"
        )

    hidden = policy.initial_state(env.batch_size, device)
    episode_start = torch.ones(env.batch_size, dtype=torch.bool, device=device)
    obs = obs_batch.obs
    finished = 0
    episode_returns = torch.zeros(env.batch_size, dtype=torch.float32)
    recordings: list[dict[str, object]] = []
    current_records = [
        {"episode_header": {"env_index": env_index}, "initial_state": {}, "actions": [], "states": []}
        for env_index in range(env.batch_size)
    ]

    try:
        while finished < args.episodes:
            with torch.no_grad():
                actions, _, _, _, hidden = policy.act(
                    obs["grid"].to(device),
                    obs["state"].to(device),
                    hidden,
                    episode_start,
                    deterministic=True,
                )

            action_indices_cpu = actions.cpu()
            step_action_masks = [action_masks[int(action_index)] for action_index in action_indices_cpu.tolist()]
            step_batch = env.step_masks(step_action_masks)
            episode_returns += step_batch.rewards

            for env_index, info in enumerate(step_batch.infos):
                record = current_records[env_index]
                if not record["initial_state"]:
                    record["initial_state"] = info.get("state", {})
                record["actions"].append(
                    {
                        "index": int(action_indices_cpu[env_index].item()),
                        "mask": int(step_action_masks[env_index]),
                    }
                )
                record["states"].append(info.get("state", {}))

            if step_batch.dones.any():
                reset_batch = env.reset(step_batch.dones.tolist())
                step_batch.obs["grid"][step_batch.dones] = reset_batch.obs["grid"][step_batch.dones]
                step_batch.obs["state"][step_batch.dones] = reset_batch.obs["state"][step_batch.dones]
                hidden = policy.mask_hidden(hidden, step_batch.dones.to(device))

                for env_index, done in enumerate(step_batch.dones.tolist()):
                    if not done:
                        continue
                    print(
                        f"eval_episode env={env_index} return={episode_returns[env_index].item():.3f} "
                        f"reason={step_batch.infos[env_index].get('terminal_reason', 'unknown')}"
                    )
                    if len(recordings) < args.episodes:
                        recordings.append(current_records[env_index])
                    current_records[env_index] = {
                        "episode_header": {"env_index": env_index},
                        "initial_state": {},
                        "actions": [],
                        "states": [],
                    }
                    episode_returns[env_index] = 0.0
                    finished += 1
                    if finished >= args.episodes:
                        break

            episode_start = step_batch.dones.to(device)
            obs = step_batch.obs
    finally:
        env.close()

    if args.record_path:
        record_path = Path(args.record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with record_path.open("w", encoding="utf-8") as handle:
            json.dump(recordings, handle, indent=2)
        print(f"wrote {len(recordings)} episodes to {record_path}")


if __name__ == "__main__":
    main()
