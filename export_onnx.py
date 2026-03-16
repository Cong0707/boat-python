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
    parser.add_argument("--opset-version", type=int, default=18)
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
    grid_height = int(schema.get("grid_height") or schema["grid_size"])
    grid_width = int(schema.get("grid_width") or schema["grid_size"])
    grid = torch.zeros(batch, int(schema["grid_channels"]), grid_height, grid_width, device=device)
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
        opset_version=max(18, int(args.opset_version)),
    )
    print(f"exported ONNX model to {output_path} with opset {max(18, int(args.opset_version))}")


if __name__ == "__main__":
    main()
