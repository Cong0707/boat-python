from __future__ import annotations

import array
from dataclasses import dataclass
import json
import struct
import sys
import time
from typing import Any

import torch

from .client import BoatSimClient


@dataclass
class StepBatch:
    obs: dict[str, torch.Tensor]
    rewards: torch.Tensor
    dones: torch.Tensor
    infos: list[dict[str, Any]]
    timings: dict[str, float]
    payload_ref: bytearray | bytes | None = None


class BoatSimEnv:
    def __init__(
        self,
        track_path: str,
        net_profile_path: str,
        host: str = "127.0.0.1",
        port: int = 45999,
    ) -> None:
        self.client = BoatSimClient(host=host, port=port)
        self.schema = self.client.init()
        self.client.load_track(track_path)
        self.client.set_net_profile(net_profile_path)
        self.schema = self.client.init()
        self.pin_memory = self._should_pin_memory()
        raw_action_masks = self.schema.get("action_masks")
        if isinstance(raw_action_masks, list) and raw_action_masks:
            self.action_masks = [int(value) for value in raw_action_masks]
        else:
            self.action_masks = list(range(int(self.schema["action_space"])))

    @property
    def batch_size(self) -> int:
        return int(self.schema["batch_size"])

    @property
    def grid_channels(self) -> int:
        return int(self.schema["grid_channels"])

    @property
    def grid_size(self) -> int:
        return int(self.schema.get("grid_size") or max(self.grid_height, self.grid_width))

    @property
    def grid_height(self) -> int:
        return int(self.schema.get("grid_height") or self.schema["grid_size"])

    @property
    def grid_width(self) -> int:
        return int(self.schema.get("grid_width") or self.schema["grid_size"])

    @property
    def state_features(self) -> int:
        return int(self.schema["state_features"])

    @property
    def action_space(self) -> int:
        return len(self.action_masks)

    def _should_pin_memory(self) -> bool:
        if not torch.cuda.is_available():
            return False
        payload_bytes = (
            self.batch_size * self.grid_channels * self.grid_height * self.grid_width * 4
            + self.batch_size * self.state_features * 4
            + self.batch_size * 4
            + self.batch_size
        )
        return payload_bytes >= 8 * 1024 * 1024

    def close(self) -> None:
        self.client.close()

    def reset(self, mask: list[bool] | None = None) -> StepBatch:
        started_at = time.perf_counter()
        payload = self.client.reset_batch_binary(mask)
        rpc_seconds = time.perf_counter() - started_at
        return self._convert(payload, rpc_seconds=rpc_seconds)

    def step(self, action_indices: list[int]) -> StepBatch:
        action_masks = [self.action_mask_for_index(action_index) for action_index in action_indices]
        return self.step_masks(action_masks)

    def step_masks(self, action_masks: list[int]) -> StepBatch:
        started_at = time.perf_counter()
        payload = self.client.step_batch_binary([int(action_mask) for action_mask in action_masks])
        rpc_seconds = time.perf_counter() - started_at
        return self._convert(payload, rpc_seconds=rpc_seconds)

    def action_mask_for_index(self, action_index: int) -> int:
        index = int(action_index)
        if index < 0 or index >= len(self.action_masks):
            raise IndexError(f"Invalid action index: {action_index}")
        return self.action_masks[index]

    def _convert(self, payload: bytearray | bytes | dict[str, Any], *, rpc_seconds: float) -> StepBatch:
        convert_started_at = time.perf_counter()
        if isinstance(payload, (bytes, bytearray)) and payload.startswith(b"BT01"):
            batch = self._convert_binary(payload, rpc_seconds=rpc_seconds)
            batch.timings["convert_seconds"] = float(time.perf_counter() - convert_started_at)
            return batch
        obs = payload["obs"]
        batch = StepBatch(
            obs={
                "grid": torch.tensor(obs["grid"], dtype=torch.float32, pin_memory=self.pin_memory),
                "state": torch.tensor(obs["state"], dtype=torch.float32, pin_memory=self.pin_memory),
            },
            rewards=torch.tensor(payload["rewards"], dtype=torch.float32, pin_memory=self.pin_memory),
            dones=torch.tensor(payload["dones"], dtype=torch.bool, pin_memory=self.pin_memory),
            infos=list(payload["infos"]),
            timings={
                "rpc_seconds": float(rpc_seconds),
                "convert_seconds": float(time.perf_counter() - convert_started_at),
            },
            payload_ref=None,
        )
        return batch

    def _convert_binary(self, payload: bytearray | bytes, *, rpc_seconds: float) -> StepBatch:
        buffer = memoryview(payload)
        offset = 4
        info_length = struct.unpack_from("<I", buffer, offset)[0]
        offset += 4

        grid_count = self.batch_size * self.grid_channels * self.grid_height * self.grid_width
        state_count = self.batch_size * self.state_features
        reward_count = self.batch_size

        grid = self._float_tensor_from_payload(buffer, offset, grid_count).reshape(
            self.batch_size,
            self.grid_channels,
            self.grid_height,
            self.grid_width,
        )
        offset += grid_count * 4
        state = self._float_tensor_from_payload(buffer, offset, state_count).reshape(self.batch_size, self.state_features)
        offset += state_count * 4
        rewards = self._float_tensor_from_payload(buffer, offset, reward_count)
        offset += reward_count * 4
        dones = self._bool_tensor_from_payload(buffer, offset, self.batch_size)
        offset += self.batch_size
        infos = json.loads(buffer[offset : offset + info_length].tobytes().decode("utf-8"))
        return StepBatch(
            obs={"grid": grid, "state": state},
            rewards=rewards,
            dones=dones,
            infos=list(infos),
            timings={
                "rpc_seconds": float(rpc_seconds),
                "convert_seconds": 0.0,
            },
            payload_ref=payload,
        )

    def _float_tensor_from_payload(self, payload: memoryview, offset: int, count: int) -> torch.Tensor:
        if hasattr(torch, "frombuffer"):
            tensor = torch.frombuffer(payload, dtype=torch.float32, count=count, offset=offset)
            if self.pin_memory:
                tensor = tensor.clone().pin_memory()
        else:
            values = array.array("f")
            values.frombytes(payload[offset : offset + count * 4].tobytes())
            if sys.byteorder != "little":
                values.byteswap()
            tensor = torch.tensor(values, dtype=torch.float32)
        if self.pin_memory:
            tensor = tensor.pin_memory()
        return tensor

    def _bool_tensor_from_payload(self, payload: memoryview, offset: int, count: int) -> torch.Tensor:
        if hasattr(torch, "frombuffer"):
            raw = torch.frombuffer(payload, dtype=torch.uint8, count=count, offset=offset)
            tensor = raw.ne(0)
        else:
            tensor = torch.tensor(list(payload[offset : offset + count].tobytes()), dtype=torch.uint8).ne(0)
        if self.pin_memory:
            tensor = tensor.pin_memory()
        return tensor
