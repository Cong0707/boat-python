from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib import error as urllib_error
from urllib import request as urllib_request

if TYPE_CHECKING:
    import torch


class _LatestPayloadPublisher:
    def __init__(
        self,
        *,
        output_path: Path,
        publish_url: str | None,
        http_timeout_seconds: float,
        label: str,
    ) -> None:
        self.output_path = output_path
        self.publish_url = publish_url
        self.http_timeout_seconds = max(0.05, float(http_timeout_seconds))
        self.label = label
        self.last_error_at = 0.0
        self._pending: bytes | None = None
        self._closed = False
        self._condition = threading.Condition()
        self._worker = threading.Thread(target=self._run, name=f"{label}_publisher", daemon=True)
        self._worker.start()

    def submit(self, payload_bytes: bytes) -> None:
        with self._condition:
            if self._closed:
                return
            self._pending = payload_bytes
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._worker.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None and self._closed:
                    return
                payload_bytes = self._pending
                self._pending = None
            if payload_bytes is None:
                continue
            self._deliver(payload_bytes)

    def _deliver(self, payload_bytes: bytes) -> None:
        if self.publish_url:
            request = urllib_request.Request(
                self.publish_url,
                data=payload_bytes,
                headers={"Content-Type": "application/json; charset=utf-8"},
                method="POST",
            )
            try:
                with urllib_request.urlopen(request, timeout=self.http_timeout_seconds):
                    return
            except (OSError, urllib_error.URLError) as exc:
                self._log_error(exc)
                return

        temp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        try:
            temp_path.write_bytes(payload_bytes)
            temp_path.replace(self.output_path)
        except OSError as exc:
            self._log_error(exc)

    def _log_error(self, exc: Exception) -> None:
        now = time.time()
        if now - self.last_error_at >= 5.0:
            self.last_error_at = now
            print(f"{self.label}_publish_failed target={self.publish_url or self.output_path} error={exc}")


class LivePreviewWriter:
    def __init__(
        self,
        output_path: str | Path,
        interval_seconds: float,
        track_meta: dict[str, Any],
        env_index: int,
        publish_url: str | None = None,
        http_timeout_seconds: float = 0.25,
    ) -> None:
        self.output_path = Path(output_path)
        self.interval_seconds = max(0.016, interval_seconds)
        self.track_meta = track_meta
        self.env_index = env_index
        self.publish_url = publish_url
        self.http_timeout_seconds = max(0.05, float(http_timeout_seconds))
        self.last_write_at = 0.0
        self._track_sent = False
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._publisher = _LatestPayloadPublisher(
            output_path=self.output_path,
            publish_url=self.publish_url,
            http_timeout_seconds=self.http_timeout_seconds,
            label="live_preview",
        )

    def _resolve_obs_index(self, obs: dict[str, "torch.Tensor"]) -> int:
        batch_size = int(obs["grid"].shape[0]) if obs and "grid" in obs else 0
        if batch_size <= 1:
            return 0
        return max(0, min(self.env_index, batch_size - 1))

    def should_publish(self, now: float | None = None) -> bool:
        current_time = time.time() if now is None else float(now)
        return current_time - self.last_write_at >= self.interval_seconds

    def publish(
        self,
        obs: dict[str, "torch.Tensor"],
        info: dict[str, Any],
        *,
        reward: float,
        done: bool,
        action_index: int,
        action_mask: int,
        update: int,
        global_step: int,
        episode_return: float,
        steps_per_second: float | None,
        population: list[dict[str, Any]] | None = None,
        map_population: list[dict[str, Any]] | None = None,
        model_index: int | None = None,
        population_size: int | None = None,
        timings: dict[str, float] | None = None,
        terminal_reason: str | None = None,
    ) -> bool:
        now = time.time()
        if now - self.last_write_at < self.interval_seconds:
            return False
        self.last_write_at = now
        obs_index = self._resolve_obs_index(obs)

        payload = {
            "source": "train.py",
            "timestamp": now,
            "env_index": self.env_index,
            "obs": self._serialize_obs(obs, obs_index),
            "reward": float(reward),
            "done": bool(done),
            "action": int(action_mask),
            "action_index": int(action_index),
            "action_mask": int(action_mask),
            "info": info,
            "training": {
                "update": int(update),
                "global_step": int(global_step),
                "episode_return": float(episode_return),
                "steps_per_second": None if steps_per_second is None else float(steps_per_second),
            },
        }
        if population:
            payload["population"] = [dict(item) for item in population]
        if map_population:
            payload["map_population"] = [dict(item) for item in map_population]
        if model_index is not None:
            payload["training"]["model_index"] = int(model_index)
        if population_size is not None:
            payload["training"]["population_size"] = int(population_size)
        if timings:
            payload["training"]["timings"] = {key: float(value) for key, value in timings.items()}
        if terminal_reason is not None:
            payload["training"]["last_terminal_reason"] = terminal_reason
        if not self.publish_url or not self._track_sent:
            payload["track"] = self.track_meta

        self._publisher.submit(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        self._track_sent = True
        return True

    @staticmethod
    def _serialize_obs(obs: dict[str, "torch.Tensor"], obs_index: int) -> dict[str, Any]:
        grid = obs["grid"][obs_index]
        grid_height = int(grid.shape[-2])
        grid_width = int(grid.shape[-1])
        grid_values: list[Any] | None = None
        if int(grid.numel()) <= 2048:
            grid_values = grid.tolist()
        return {
            "grid": grid_values,
            "grid_size": max(grid_height, grid_width),
            "grid_channels": int(grid.shape[-3]),
            "grid_height": grid_height,
            "grid_width": grid_width,
            "state": obs["state"][obs_index].tolist(),
        }

    def close(self) -> None:
        self._publisher.close()


class ReplayRecorder:
    def __init__(
        self,
        output_path: str | Path,
        track_meta: dict[str, Any],
        env_index: int,
        every_updates: int,
        publish_url: str | None = None,
        http_timeout_seconds: float = 0.5,
    ) -> None:
        self.output_path = Path(output_path)
        self.track_meta = track_meta
        self.env_index = env_index
        self.every_updates = max(0, int(every_updates))
        self.publish_url = publish_url
        self.http_timeout_seconds = max(0.05, float(http_timeout_seconds))
        self.next_trigger_update = self.every_updates if self.every_updates > 0 else None
        self.armed = False
        self.recording = False
        self.frames: list[dict[str, Any]] = []
        self.trigger_update: int | None = None
        self.started_at: float | None = None
        self.active_model_index: int | None = None
        self.active_population_size: int | None = None
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._publisher = _LatestPayloadPublisher(
            output_path=self.output_path,
            publish_url=self.publish_url,
            http_timeout_seconds=self.http_timeout_seconds,
            label="replay",
        )

    def _resolve_obs_index(self, obs: dict[str, "torch.Tensor"]) -> int:
        batch_size = int(obs["grid"].shape[0]) if obs and "grid" in obs else 0
        if batch_size <= 1:
            return 0
        return max(0, min(self.env_index, batch_size - 1))

    def maybe_arm(self, update: int) -> None:
        if self.every_updates <= 0 or self.recording or self.armed:
            return
        if self.next_trigger_update is not None and update >= self.next_trigger_update:
            self.armed = True
            self.trigger_update = int(update)

    def start_episode(
        self,
        *,
        obs: dict[str, "torch.Tensor"],
        info: dict[str, Any],
        update: int,
        global_step: int,
        model_index: int | None = None,
        population_size: int | None = None,
    ) -> None:
        if not self.armed or self.recording:
            return
        self.armed = False
        self.recording = True
        self.started_at = time.time()
        self.active_model_index = None if model_index is None else int(model_index)
        self.active_population_size = None if population_size is None else int(population_size)
        self.frames = [
            self._frame_payload(
                obs=obs,
                info=info,
                reward=0.0,
                done=False,
                action_index=None,
                action_mask=None,
                update=update,
                global_step=global_step,
                episode_return=0.0,
            )
        ]

    def record_step(
        self,
        *,
        obs: dict[str, "torch.Tensor"],
        info: dict[str, Any],
        reward: float,
        done: bool,
        action_index: int,
        action_mask: int,
        update: int,
        global_step: int,
        episode_return: float,
    ) -> None:
        if not self.recording:
            return
        self.frames.append(
            self._frame_payload(
                obs=obs,
                info=info,
                reward=reward,
                done=done,
                action_index=action_index,
                action_mask=action_mask,
                update=update,
                global_step=global_step,
                episode_return=episode_return,
            )
        )
        if done:
            self._finalize(info=info, episode_return=episode_return, update=update)

    def _frame_payload(
        self,
        *,
        obs: dict[str, "torch.Tensor"],
        info: dict[str, Any],
        reward: float,
        done: bool,
        action_index: int | None,
        action_mask: int | None,
        update: int,
        global_step: int,
        episode_return: float,
    ) -> dict[str, Any]:
        ticks = info.get("ticks")
        sim_time_ms = None if ticks is None else float(ticks) * 50.0
        obs_index = self._resolve_obs_index(obs)
        return {
            "index": len(self.frames),
            "timestamp": time.time(),
            "sim_time_ms": sim_time_ms,
            "update": int(update),
            "global_step": int(global_step),
            "reward": float(reward),
            "done": bool(done),
            "action": None if action_mask is None else int(action_mask),
            "action_index": None if action_index is None else int(action_index),
            "action_mask": None if action_mask is None else int(action_mask),
            "episode_return": float(episode_return),
            "model_index": self.active_model_index,
            "population_size": self.active_population_size,
            "info": dict(info),
            "obs": LivePreviewWriter._serialize_obs(obs, obs_index),
        }

    def _finalize(self, *, info: dict[str, Any], episode_return: float, update: int) -> None:
        payload = {
            "source": "train.py",
            "timestamp": time.time(),
            "env_index": self.env_index,
            "track": self.track_meta,
            "trigger_update": None if self.trigger_update is None else int(self.trigger_update),
            "saved_at_update": int(update),
            "episode_return": float(episode_return),
            "terminal_reason": info.get("terminal_reason"),
            "frame_count": len(self.frames),
            "model_index": self.active_model_index,
            "population_size": self.active_population_size,
            "frames": self.frames,
        }
        self._publisher.submit(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        self.frames = []
        self.recording = False
        self.started_at = None
        self.active_model_index = None
        self.active_population_size = None
        self.next_trigger_update = int(update) + self.every_updates if self.every_updates > 0 else None

    def close(self) -> None:
        self._publisher.close()


def load_json_artifact(path: str | Path) -> dict[str, Any] | None:
    preview_path = Path(path)
    if not preview_path.exists():
        return None
    try:
        return json.loads(preview_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_live_preview(path: str | Path) -> dict[str, Any] | None:
    return load_json_artifact(path)
