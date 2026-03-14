from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib import error as urllib_error
from urllib import request as urllib_request

if TYPE_CHECKING:
    import torch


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
        self.last_error_at = 0.0
        self._track_sent = False
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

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
        timings: dict[str, float] | None = None,
        terminal_reason: str | None = None,
    ) -> None:
        now = time.time()
        if now - self.last_write_at < self.interval_seconds:
            return
        self.last_write_at = now

        payload = {
            "source": "train.py",
            "timestamp": now,
            "env_index": self.env_index,
            "obs": {
                "grid": obs["grid"][self.env_index].tolist(),
                "state": obs["state"][self.env_index].tolist(),
            },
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
        if timings:
            payload["training"]["timings"] = {key: float(value) for key, value in timings.items()}
        if terminal_reason is not None:
            payload["training"]["last_terminal_reason"] = terminal_reason
        if not self.publish_url or not self._track_sent:
            payload["track"] = self.track_meta

        if self.publish_url:
            self._post_payload(payload)
            self._track_sent = True
            return
        temp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        temp_path.replace(self.output_path)
        self._track_sent = True

    def _post_payload(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = urllib_request.Request(
            self.publish_url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(request, timeout=self.http_timeout_seconds):
                return
        except (OSError, urllib_error.URLError) as exc:
            now = time.time()
            if now - self.last_error_at >= 5.0:
                self.last_error_at = now
                print(f"live_preview_publish_failed url={self.publish_url} error={exc}")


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
        self.last_error_at = 0.0
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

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
    ) -> None:
        if not self.armed or self.recording:
            return
        self.armed = False
        self.recording = True
        self.started_at = time.time()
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
            "info": dict(info),
            "obs": {
                "grid": obs["grid"][self.env_index].tolist(),
                "state": obs["state"][self.env_index].tolist(),
            },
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
            "frames": self.frames,
        }
        if self.publish_url:
            self._post_payload(payload)
        else:
            temp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
            temp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            temp_path.replace(self.output_path)
        self.frames = []
        self.recording = False
        self.started_at = None
        self.next_trigger_update = int(update) + self.every_updates if self.every_updates > 0 else None

    def _post_payload(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = urllib_request.Request(
            self.publish_url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(request, timeout=self.http_timeout_seconds):
                return
        except (OSError, urllib_error.URLError) as exc:
            now = time.time()
            if now - self.last_error_at >= 5.0:
                self.last_error_at = now
                print(f"replay_publish_failed url={self.publish_url} error={exc}")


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
