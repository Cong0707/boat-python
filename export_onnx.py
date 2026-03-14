from __future__ import annotations

import argparse
from pathlib import Path

import torch

from boat_train.model import BoatInferenceWrapper, BoatPolicy, checkpoint_model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the boat policy to ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    schema = checkpoint["schema"]
    model_config = checkpoint_model_config(schema)

    policy = BoatPolicy(
        grid_channels=int(schema["grid_channels"]),
        state_dim=int(schema["state_features"]),
        action_dim=int(schema["action_space"]),
        hidden_size=model_config["hidden_size"],
        encoder_dim=model_config["encoder_dim"],
        architecture=model_config["architecture"],
        transformer_layers=model_config["transformer_layers"],
        transformer_heads=model_config["transformer_heads"],
    ).to(device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.prepare_for_device()
    policy.eval()

    wrapper = BoatInferenceWrapper(policy).to(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    batch = 1
    grid = torch.zeros(batch, int(schema["grid_channels"]), int(schema["grid_size"]), int(schema["grid_size"]), device=device)
    state = torch.zeros(batch, int(schema["state_features"]), device=device)
    hidden_h = torch.zeros(1, batch, policy.hidden_size, device=device)
    hidden_c = torch.zeros(1, batch, policy.hidden_size, device=device)
    episode_start = torch.zeros(batch, device=device)

    torch.onnx.export(
        wrapper,
        (grid, state, hidden_h, hidden_c, episode_start),
        output_path.as_posix(),
        input_names=["grid", "state", "hidden_h", "hidden_c", "episode_start"],
        output_names=["logits", "value", "next_hidden_h", "next_hidden_c"],
        dynamic_axes={
            "grid": {0: "batch"},
            "state": {0: "batch"},
            "hidden_h": {1: "batch"},
            "hidden_c": {1: "batch"},
            "episode_start": {0: "batch"},
            "logits": {0: "batch"},
            "value": {0: "batch"},
            "next_hidden_h": {1: "batch"},
            "next_hidden_c": {1: "batch"},
        },
        opset_version=17,
    )
    print(f"exported ONNX model to {output_path}")


if __name__ == "__main__":
    main()
