from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from boat_train.client import BoatSimClient
from boat_train.live_preview import load_json_artifact
from boat_train.track_tools import create_blank_track, create_loop_track, normalize_track, validate_track

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "workbench_static"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
TRACK_DIRS = [PROJECT_ROOT / "tracks", EXAMPLES_DIR]
NET_PROFILE_DIRS = [EXAMPLES_DIR]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

DEFAULT_WORKBENCH_PORT = 8765
DEFAULT_SIM_HOST = "127.0.0.1"
DEFAULT_SIM_PORT = 45999

DEFAULT_LIVE_PREVIEW_PATH = ARTIFACTS_DIR / "live_preview.json"
DEFAULT_REPLAY_PATH = ARTIFACTS_DIR / "live_replay.json"
SIMULATOR_START_HINT = r"D:\Develop\Minecraft\boat"
STATIC_VERSION_TOKEN = "__WORKBENCH_STATIC_VERSION__"

TRAIN_OPTION_KEYS = (
    "updates",
    "rollout_steps",
    "ppo_epochs",
    "envs_per_batch",
    "learning_rate",
    "gamma",
    "gae_lambda",
    "clip_coef",
    "ent_coef",
    "vf_coef",
    "max_grad_norm",
    "hidden_size",
    "encoder_dim",
    "save_every",
    "replay_every_updates",
)


def _now() -> float:
    return time.time()


def _project_relpath(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _ensure_project_dirs() -> None:
    for directory in (TRACK_DIRS[0], ARTIFACTS_DIR, CHECKPOINTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _static_version() -> str:
    latest_mtime_ns = 0
    for path in STATIC_DIR.rglob("*"):
        if not path.is_file():
            continue
        try:
            latest_mtime_ns = max(latest_mtime_ns, path.stat().st_mtime_ns)
        except OSError:
            continue
    return str(latest_mtime_ns or time.time_ns())


def _probe_simulator(host: str, port: int, *, timeout: float = 1.0) -> dict[str, Any]:
    checked_at = _now()
    client: BoatSimClient | None = None
    try:
        client = BoatSimClient(host=host, port=port, timeout=timeout)
        schema = client.init()
        return {
            "running": True,
            "host": host,
            "port": int(port),
            "checked_at": checked_at,
            "manual_start_required": True,
            "batch_size": schema.get("batch_size"),
            "action_space": schema.get("action_space"),
            "grid_size": schema.get("grid_size"),
            "grid_height": schema.get("grid_height"),
            "grid_width": schema.get("grid_width"),
        }
    except Exception as exc:
        return {
            "running": False,
            "host": host,
            "port": int(port),
            "checked_at": checked_at,
            "manual_start_required": True,
            "error": str(exc),
        }
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def _require_simulator(host: str, port: int, *, timeout: float = 2.0) -> dict[str, Any]:
    status = _probe_simulator(host, port, timeout=timeout)
    if status["running"]:
        return status
    error_text = status.get("error") or "未知错误"
    raise RuntimeError(
        f"无法连接到模拟器 {host}:{port}。请先在 Java 工程中手动启动模拟器后再继续。"
        f"建议工程目录：{SIMULATOR_START_HINT}。原始错误：{error_text}"
    )


def _resolve_json_path(
    path_text: str,
    *,
    allowed_dirs: list[Path],
    create_parent: bool = False,
) -> Path:
    candidate_input = Path(path_text)
    candidate = candidate_input.resolve() if candidate_input.is_absolute() else (PROJECT_ROOT / candidate_input).resolve()
    if candidate.suffix.lower() != ".json":
        raise RuntimeError("只允许使用 .json 文件。")
    if not any(_is_within(candidate, directory) for directory in allowed_dirs):
        raise RuntimeError("文件路径不在允许的项目目录内。")
    if create_parent:
        candidate.parent.mkdir(parents=True, exist_ok=True)
    elif not candidate.exists():
        raise RuntimeError(f"文件不存在：{path_text}")
    return candidate


def _resolve_checkpoint_dir(path_text: str | None) -> Path:
    text = (path_text or "checkpoints").strip() or "checkpoints"
    raw_path = Path(text)
    candidate = raw_path.resolve() if raw_path.is_absolute() else (PROJECT_ROOT / raw_path).resolve()
    if not _is_within(candidate, PROJECT_ROOT):
        raise RuntimeError("checkpoint 目录必须位于当前项目内。")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


class LogBuffer:
    def __init__(self, max_lines: int = 1200) -> None:
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._lock = threading.Lock()

    def append(self, line: str) -> None:
        with self._lock:
            self._lines.append(line.rstrip("\n"))

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()

    def text(self, limit: int = 400) -> str:
        with self._lock:
            return "\n".join(list(self._lines)[-limit:])


class ManagedProcess:
    def __init__(self, name: str) -> None:
        self.name = name
        self.log_buffer = LogBuffer()
        self.process: subprocess.Popen[str] | None = None
        self.command: list[str] = []
        self.started_at: float | None = None
        self._lock = threading.RLock()

    def start(self, command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
        with self._lock:
            if self.is_running():
                return
            self.log_buffer.clear()
            final_env = os.environ.copy()
            if env:
                final_env.update(env)
            self.command = command[:]
            self.process = subprocess.Popen(
                command,
                cwd=str(cwd),
                env=final_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.started_at = _now()
            threading.Thread(target=self._drain_output, daemon=True).start()

    def _drain_output(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self.log_buffer.append(line)

    def stop(self) -> None:
        with self._lock:
            process = self.process
            if process is None:
                return
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            self.process = None

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def status(self) -> dict[str, Any]:
        process = self.process
        return {
            "running": self.is_running(),
            "pid": None if process is None else process.pid,
            "started_at": self.started_at,
            "command": self.command,
            "returncode": None if process is None or process.poll() is None else process.returncode,
        }


class TrainingManager:
    def __init__(
        self,
        *,
        live_preview_path: Path,
        replay_path: Path,
        stop_request_path: Path,
        workbench_url: str,
    ) -> None:
        self.live_preview_path = live_preview_path
        self.replay_path = replay_path
        self.stop_request_path = stop_request_path
        self.workbench_url = workbench_url.rstrip("/")
        self.proc = ManagedProcess("training")
        self.checkpoint_dir = CHECKPOINTS_DIR
        self.resume_checkpoint: str | None = None
        self.last_args: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._artifact_lock = threading.RLock()
        self._live_preview_payload: dict[str, Any] | None = None
        self._live_preview_track: dict[str, Any] | None = None
        self._replay_payload: dict[str, Any] | None = None

    def start(
        self,
        *,
        simulator_host: str,
        simulator_port: int,
        track_path: Path,
        net_profile_path: Path,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            if self.proc.is_running():
                raise RuntimeError("训练已经在运行。")

            _require_simulator(simulator_host, simulator_port, timeout=3.0)
            self.checkpoint_dir = _resolve_checkpoint_dir(str(options.get("checkpoint_dir") or "checkpoints"))
            if self.stop_request_path.exists():
                self.stop_request_path.unlink()
            self.clear_artifacts()

            resume_latest = bool(options.get("resume_latest", False))
            explicit_resume = str(options.get("resume_checkpoint") or "").strip() or None
            self.resume_checkpoint = explicit_resume

            command = [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "train.py"),
                "--host",
                simulator_host,
                "--port",
                str(int(simulator_port)),
                "--track",
                str(track_path),
                "--net-profile",
                str(net_profile_path),
                "--checkpoint-dir",
                str(self.checkpoint_dir),
                "--live-preview-path",
                str(self.live_preview_path),
                "--replay-path",
                str(self.replay_path),
                "--stop-request-path",
                str(self.stop_request_path),
                "--workbench-url",
                self.workbench_url,
            ]
            if self.resume_checkpoint:
                command.extend(["--resume-checkpoint", self.resume_checkpoint])
            elif resume_latest:
                command.append("--resume-latest")
            for key in TRAIN_OPTION_KEYS:
                value = options.get(key)
                if value is None or value == "" or value is False:
                    continue
                command.extend([f"--{key.replace('_', '-')}", str(value)])

            self.last_args = {
                "simulator_host": simulator_host,
                "simulator_port": int(simulator_port),
                "track_path": _project_relpath(track_path),
                "net_profile_path": _project_relpath(net_profile_path),
                "options": copy.deepcopy(options),
            }
            process_env = {
                "PYTHONUNBUFFERED": "1",
            }
            if sys.platform != "win32":
                process_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            self.proc.start(
                command,
                cwd=PROJECT_ROOT,
                env=process_env,
            )
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            process = self.proc.process
            if process is not None and process.poll() is None:
                self.stop_request_path.parent.mkdir(parents=True, exist_ok=True)
                self.stop_request_path.write_text("stop\n", encoding="utf-8")
                deadline = _now() + 10.0
                while _now() < deadline:
                    if process.poll() is not None:
                        break
                    time.sleep(0.1)
            self.proc.stop()
            if self.stop_request_path.exists():
                self.stop_request_path.unlink()
            return self.status()

    def status(self, *, include_logs: bool = False) -> dict[str, Any]:
        status = self.proc.status()
        status["checkpoint_dir"] = _project_relpath(self.checkpoint_dir)
        status["latest_checkpoint"] = self._latest_checkpoint()
        status["resume_checkpoint"] = self.resume_checkpoint
        status["live_preview_path"] = _project_relpath(self.live_preview_path)
        status["replay_path"] = _project_relpath(self.replay_path)
        status["last_args"] = copy.deepcopy(self.last_args)
        if include_logs:
            status["logs"] = self.proc.log_buffer.text()
        return status

    def clear_artifacts(self) -> None:
        with self._artifact_lock:
            self._live_preview_payload = None
            self._live_preview_track = None
            self._replay_payload = None
        for path in (self.live_preview_path, self.replay_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass

    def publish_live_preview(self, payload: dict[str, Any]) -> None:
        with self._artifact_lock:
            self._live_preview_payload = copy.deepcopy(payload)
            if "track" in payload and payload["track"] is not None:
                self._live_preview_track = payload["track"]

    def publish_replay(self, payload: dict[str, Any]) -> None:
        with self._artifact_lock:
            self._replay_payload = copy.deepcopy(payload)

    def live_preview(self, *, include_track: bool = False) -> dict[str, Any] | None:
        with self._artifact_lock:
            payload = self._live_preview_payload
            track = self._live_preview_track
        if payload is None:
            return load_json_artifact(self.live_preview_path)
        if include_track and "track" not in payload and track is not None:
            merged = dict(payload)
            merged["track"] = track
            return merged
        return payload

    def replay(self) -> dict[str, Any] | None:
        with self._artifact_lock:
            payload = self._replay_payload
        return payload if payload is not None else load_json_artifact(self.replay_path)

    def _latest_checkpoint(self) -> str | None:
        candidates = sorted(self.checkpoint_dir.glob("*.pt"))
        if not candidates:
            candidates = sorted(self.checkpoint_dir.rglob("*.pt"))
        if not candidates:
            return None
        latest = max(candidates, key=lambda path: path.stat().st_mtime)
        return _project_relpath(latest)


class InteractiveSessionManager:
    REALTIME_TICK_SECONDS = 0.05

    def __init__(self, *, workbench_url: str) -> None:
        self.workbench_url = workbench_url.rstrip("/")
        self.client: BoatSimClient | None = None
        self.track: dict[str, Any] | None = None
        self.track_path: str | None = None
        self.net_profile_path: str | None = None
        self.simulator_host: str | None = None
        self.simulator_port: int | None = None
        self.env_index = 0
        self.last_frame: dict[str, Any] | None = None
        self.control_action = 0
        self.ticks_per_update = 1
        self.loop_interval_seconds = self.REALTIME_TICK_SECONDS
        self.started_at: float | None = None
        self.last_error: str | None = None
        self._loop_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._lock = threading.RLock()
        self._client_lock = threading.Lock()

    def start(
        self,
        *,
        simulator_host: str,
        simulator_port: int,
        track_path: Path,
        track: dict[str, Any],
        net_profile_path: Path,
        env_index: int,
        ticks_per_update: int,
    ) -> dict[str, Any]:
        self.stop()
        _require_simulator(simulator_host, simulator_port, timeout=2.0)
        client = BoatSimClient(host=simulator_host, port=simulator_port)
        try:
            client.init()
            client.load_track(str(track_path))
            client.set_net_profile(str(net_profile_path))
            client.set_preview_target(f"{self.workbench_url}/api/simulator-preview", 33)
            initial_frame = self._decorate_frame(
                client.reset_single(env_index=env_index, debug=True),
                action=0,
            )
            client.set_single_action(env_index=env_index, action=0)
            client.start_realtime(interval_ms=max(16, round(self.REALTIME_TICK_SECONDS * 1000.0 * max(1, int(ticks_per_update)))))
        except Exception:
            try:
                client.close()
            except Exception:
                pass
            raise

        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=self._loop,
            args=(stop_event,),
            name="interactive_realtime_loop",
            daemon=True,
        )
        with self._lock:
            self.client = client
            self.track = copy.deepcopy(track)
            self.track_path = _project_relpath(track_path)
            self.net_profile_path = _project_relpath(net_profile_path)
            self.simulator_host = simulator_host
            self.simulator_port = int(simulator_port)
            self.env_index = int(env_index)
            self.control_action = 0
            self.ticks_per_update = max(1, int(ticks_per_update))
            self.loop_interval_seconds = self.REALTIME_TICK_SECONDS * float(self.ticks_per_update)
            self.last_frame = initial_frame
            self.last_error = None
            self.started_at = _now()
            self._stop_event = stop_event
            self._loop_thread = loop_thread
        loop_thread.start()
        return self.status()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            client = self._require_client()
            env_index = self.env_index
            control_action = self.control_action
        with self._client_lock:
            frame = client.reset_single(env_index=env_index, debug=True)
            client.set_single_action(env_index=env_index, action=control_action)
        with self._lock:
            if self.client is client:
                self.last_frame = self._decorate_frame(frame, action=control_action)
                self.last_error = None
            return self.status()

    def step(self, action: int, ticks: int) -> dict[str, Any]:
        return self.control(action=int(action), ticks=ticks)

    def control(self, action: int, ticks: int | None = None) -> dict[str, Any]:
        with self._lock:
            client = self._require_client()
            env_index = self.env_index
            self.control_action = int(action) & 0x0F
            if ticks is not None:
                self.ticks_per_update = max(1, int(ticks))
                self.loop_interval_seconds = self.REALTIME_TICK_SECONDS * float(self.ticks_per_update)
            current_action = self.control_action
            interval_ms = max(16, round(self.loop_interval_seconds * 1000.0))
        with self._client_lock:
            client.set_single_action(env_index=env_index, action=current_action)
            client.start_realtime(interval_ms=interval_ms)
        with self._lock:
            return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            stop_event = self._stop_event
            loop_thread = self._loop_thread
            client = self.client
            self._stop_event = None
            self._loop_thread = None
            self.client = None
            self.track = None
            self.last_frame = None
            self.track_path = None
            self.net_profile_path = None
            self.simulator_host = None
            self.simulator_port = None
            self.env_index = 0
            self.control_action = 0
            self.ticks_per_update = 1
            self.loop_interval_seconds = self.REALTIME_TICK_SECONDS
            self.started_at = None
            self.last_error = None
        if stop_event is not None:
            stop_event.set()
        if loop_thread is not None and loop_thread.is_alive() and loop_thread is not threading.current_thread():
            loop_thread.join(timeout=2.0)
        if client is not None:
            with self._client_lock:
                try:
                    client.stop_realtime()
                except Exception:
                    pass
                try:
                    client.close()
                except Exception:
                    pass
        return self.status()

    def status(self) -> dict[str, Any]:
        loop_thread = self._loop_thread
        return {
            "active": self.client is not None and loop_thread is not None and loop_thread.is_alive(),
            "track": copy.deepcopy(self.track),
            "track_path": self.track_path,
            "net_profile_path": self.net_profile_path,
            "simulator_host": self.simulator_host,
            "simulator_port": self.simulator_port,
            "env_index": self.env_index,
            "control_action": self.control_action,
            "ticks_per_update": self.ticks_per_update,
            "loop_interval_ms": round(self.loop_interval_seconds * 1000.0, 1),
            "started_at": self.started_at,
            "last_error": self.last_error,
            "frame": copy.deepcopy(self.last_frame),
        }

    def _require_client(self) -> BoatSimClient:
        if self.client is None:
            raise RuntimeError("交互会话尚未启动。")
        return self.client

    def _loop(self, stop_event: threading.Event) -> None:
        next_deadline = time.perf_counter()
        while not stop_event.is_set():
            with self._lock:
                client = self.client
                env_index = self.env_index
                action = self.control_action
                ticks_per_update = self.ticks_per_update
                interval_seconds = self.loop_interval_seconds
                current_frame = self.last_frame
            if client is None:
                return
            try:
                with self._client_lock:
                    frame = client.get_state(env_index=env_index, debug=True)
            except Exception as exc:
                with self._lock:
                    if self._stop_event is stop_event:
                        self.last_error = str(exc)
                        self.client = None
                        self._loop_thread = None
                        self._stop_event = None
                with self._client_lock:
                    try:
                        client.close()
                    except Exception:
                        pass
                return
            with self._lock:
                if self._stop_event is stop_event and self.client is client:
                    self.last_frame = self._decorate_frame(frame, action=action)
                    self.last_error = None
            next_deadline += max(self.REALTIME_TICK_SECONDS, interval_seconds)
            now = time.perf_counter()
            if next_deadline < now:
                next_deadline = now
            stop_event.wait(max(0.0, next_deadline - now))

    def _decorate_frame(self, frame: dict[str, Any], *, action: int) -> dict[str, Any]:
        result = copy.deepcopy(frame)
        result["timestamp"] = _now()
        result["action_mask"] = int(action) & 0x0F
        result["action"] = int(action) & 0x0F
        return result


@dataclass
class WorkbenchPaths:
    live_preview_path: Path
    replay_path: Path
    temp_training_track_path: Path
    temp_interactive_track_path: Path


class WorkbenchState:
    def __init__(
        self,
        *,
        simulator_host: str,
        simulator_port: int,
        workbench_url: str,
    ) -> None:
        _ensure_project_dirs()
        self.simulator_host = simulator_host
        self.simulator_port = int(simulator_port)
        self.paths = WorkbenchPaths(
            live_preview_path=DEFAULT_LIVE_PREVIEW_PATH,
            replay_path=DEFAULT_REPLAY_PATH,
            temp_training_track_path=ARTIFACTS_DIR / "workbench_training_track.json",
            temp_interactive_track_path=ARTIFACTS_DIR / "workbench_interactive_track.json",
        )
        self.training = TrainingManager(
            live_preview_path=self.paths.live_preview_path,
            replay_path=self.paths.replay_path,
            stop_request_path=ARTIFACTS_DIR / "training_stop.request",
            workbench_url=workbench_url,
        )
        self.interactive = InteractiveSessionManager(workbench_url=workbench_url)
        self._simulator_preview_lock = threading.RLock()
        self._simulator_preview_payload: dict[str, Any] | None = None
        self._simulator_preview_track: dict[str, Any] | None = None

    def simulator_status(self) -> dict[str, Any]:
        return _probe_simulator(self.simulator_host, self.simulator_port)

    def list_tracks(self) -> list[str]:
        seen: set[str] = set()
        tracks: list[str] = []
        for directory in TRACK_DIRS:
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.json")):
                if "net_profile" in path.name:
                    continue
                rel_path = _project_relpath(path)
                if rel_path not in seen:
                    seen.add(rel_path)
                    tracks.append(rel_path)
        return tracks

    def list_net_profiles(self) -> list[str]:
        seen: set[str] = set()
        profiles: list[str] = []
        for directory in NET_PROFILE_DIRS:
            if not directory.exists():
                continue
            for path in sorted(directory.glob("*.json")):
                if "net_profile" not in path.name:
                    continue
                rel_path = _project_relpath(path)
                if rel_path not in seen:
                    seen.add(rel_path)
                    profiles.append(rel_path)
        return profiles

    def read_track(self, rel_path: str) -> dict[str, Any]:
        path = _resolve_json_path(rel_path, allowed_dirs=TRACK_DIRS)
        return normalize_track(json.loads(path.read_text(encoding="utf-8")))

    def save_track(self, rel_path: str, track: dict[str, Any]) -> dict[str, Any]:
        path = _resolve_json_path(rel_path, allowed_dirs=TRACK_DIRS, create_parent=True)
        normalized = normalize_track(track)
        validation = validate_track(normalized)
        if validation["errors"]:
            raise RuntimeError("赛道校验失败：" + "；".join(validation["errors"]))
        path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"path": _project_relpath(path), "validation": validation}

    def new_template(self, kind: str, width: int, height: int) -> dict[str, Any]:
        if kind == "blank":
            return create_blank_track(width, height)
        if kind == "loop":
            return create_loop_track(width, height)
        raise RuntimeError(f"未知模板类型：{kind}")

    def validate_editor_track(self, track: dict[str, Any]) -> dict[str, Any]:
        normalized = normalize_track(track)
        validation = validate_track(normalized)
        return {"track": normalized, "validation": validation}

    def status(self, *, include_logs: bool = False) -> dict[str, Any]:
        return {
            "tracks": self.list_tracks(),
            "net_profiles": self.list_net_profiles(),
            "simulator": self.simulator_status(),
            "training": self.training.status(include_logs=include_logs),
            "interactive": self.interactive.status(),
            "live_preview_available": self.training.live_preview() is not None,
            "simulator_preview_available": self.simulator_preview() is not None,
            "replay_available": self.training.replay() is not None,
        }

    def training_live_preview(self, *, include_track: bool = False) -> dict[str, Any] | None:
        return self.training.live_preview(include_track=include_track)

    def training_replay(self) -> dict[str, Any] | None:
        return self.training.replay()

    def publish_simulator_preview(self, payload: dict[str, Any]) -> None:
        with self._simulator_preview_lock:
            self._simulator_preview_payload = copy.deepcopy(payload)
            if "track" in payload and payload["track"] is not None:
                self._simulator_preview_track = payload["track"]

    def simulator_preview(self, *, include_track: bool = False) -> dict[str, Any] | None:
        with self._simulator_preview_lock:
            payload = self._simulator_preview_payload
            track = self._simulator_preview_track
        if payload is None:
            return None
        if include_track and "track" not in payload and track is not None:
            merged = dict(payload)
            merged["track"] = track
            return merged
        return payload

    def start_training(self, body: dict[str, Any]) -> dict[str, Any]:
        track_path, _track = self._materialize_track_source(body, purpose="training")
        net_profile_path = _resolve_json_path(
            str(body.get("net_profile_path") or "examples/net_profile_low_latency.json"),
            allowed_dirs=NET_PROFILE_DIRS,
        )
        options = dict(body.get("options") or {})
        if body.get("checkpoint_dir"):
            options["checkpoint_dir"] = body["checkpoint_dir"]
        return self.training.start(
            simulator_host=self.simulator_host,
            simulator_port=self.simulator_port,
            track_path=track_path,
            net_profile_path=net_profile_path,
            options=options,
        )

    def start_interactive(self, body: dict[str, Any]) -> dict[str, Any]:
        track_path, track = self._materialize_track_source(body, purpose="interactive")
        net_profile_path = _resolve_json_path(
            str(body.get("net_profile_path") or "examples/net_profile_low_latency.json"),
            allowed_dirs=NET_PROFILE_DIRS,
        )
        env_index = int(body.get("env_index", 0))
        return self.interactive.start(
            simulator_host=self.simulator_host,
            simulator_port=self.simulator_port,
            track_path=track_path,
            track=track,
            net_profile_path=net_profile_path,
            env_index=env_index,
            ticks_per_update=max(1, int(body.get("ticks", 1))),
        )

    def _materialize_track_source(self, body: dict[str, Any], *, purpose: str) -> tuple[Path, dict[str, Any]]:
        if "track" in body and body["track"] is not None:
            normalized = normalize_track(body["track"])
            validation = validate_track(normalized)
            if validation["errors"]:
                raise RuntimeError("赛道校验失败：" + "；".join(validation["errors"]))
            temp_path = (
                self.paths.temp_training_track_path
                if purpose == "training"
                else self.paths.temp_interactive_track_path
            )
            temp_path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False), encoding="utf-8")
            return temp_path, normalized

        rel_path = str(body.get("track_path") or body.get("path") or "").strip()
        if not rel_path:
            raise RuntimeError("必须提供赛道路径或内联赛道。")
        track_path = _resolve_json_path(rel_path, allowed_dirs=TRACK_DIRS)
        track = normalize_track(json.loads(track_path.read_text(encoding="utf-8")))
        return track_path, track


WORKBENCH_STATE: WorkbenchState | None = None


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "BoatWorkbench/0.2"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/"):
            self._handle_api_get(parsed)
            return
        self._serve_static(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        body = self._read_json_body()
        state = self._require_state()
        try:
            if parsed.path == "/api/tracks/template":
                self._send_json(
                    {
                        "track": state.new_template(
                            kind=str(body.get("kind", "blank")),
                            width=int(body.get("width", 256)),
                            height=int(body.get("height", 256)),
                        )
                    }
                )
            elif parsed.path == "/api/validate-track":
                self._send_json(state.validate_editor_track(body.get("track") or {}))
            elif parsed.path == "/api/simulator/start":
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    "Python 端已移除自动启动 Java 的逻辑，请先手动启动模拟器。",
                )
            elif parsed.path == "/api/simulator/stop":
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST,
                    "Python 端不会停止 Java 模拟器，请在 Java 工程侧手动结束。",
                )
            elif parsed.path == "/api/interactive/start":
                self._send_json(state.start_interactive(body))
            elif parsed.path == "/api/interactive/reset":
                self._send_json(state.interactive.reset())
            elif parsed.path == "/api/interactive/control":
                self._send_json(
                    state.interactive.control(
                        int(body.get("action", 0)),
                        int(body["ticks"]) if "ticks" in body and body.get("ticks") not in (None, "") else None,
                    )
                )
            elif parsed.path == "/api/interactive/step":
                self._send_json(
                    state.interactive.step(
                        int(body.get("action", 0)),
                        max(1, int(body.get("ticks", 1))),
                    )
                )
            elif parsed.path == "/api/interactive/stop":
                self._send_json(state.interactive.stop())
            elif parsed.path == "/api/train/start":
                self._send_json(state.start_training(body))
            elif parsed.path == "/api/train/stop":
                self._send_json(state.training.stop())
            elif parsed.path == "/api/live-preview":
                state.training.publish_live_preview(body)
                self._send_json({"ok": True})
            elif parsed.path == "/api/simulator-preview":
                state.publish_simulator_preview(body)
                self._send_json({"ok": True})
            elif parsed.path == "/api/replay":
                state.training.publish_replay(body)
                self._send_json({"ok": True})
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"未知接口：{parsed.path}")
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def do_PUT(self) -> None:
        parsed = urlparse(self.path)
        body = self._read_json_body()
        state = self._require_state()
        try:
            if parsed.path == "/api/tracks":
                self._send_json(state.save_track(str(body.get("path", "")), body.get("track") or {}))
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"未知接口：{parsed.path}")
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def _handle_api_get(self, parsed: Any) -> None:
        query = parse_qs(parsed.query)
        state = self._require_state()
        try:
            if parsed.path == "/api/status":
                self._send_json(state.status())
            elif parsed.path == "/api/simulator/status":
                self._send_json(state.simulator_status())
            elif parsed.path == "/api/tracks":
                rel_path = query.get("path", [None])[0]
                if rel_path:
                    self._send_json({"path": rel_path, "track": state.read_track(rel_path)})
                else:
                    self._send_json({"tracks": state.list_tracks()})
            elif parsed.path == "/api/net-profiles":
                self._send_json({"net_profiles": state.list_net_profiles()})
            elif parsed.path == "/api/train/status":
                self._send_json(state.training.status())
            elif parsed.path == "/api/train/logs":
                self._send_json({"logs": state.training.proc.log_buffer.text()})
            elif parsed.path == "/api/live-preview":
                include_track = query.get("with_track", ["0"])[0] in {"1", "true", "yes"}
                self._send_json({"preview": state.training_live_preview(include_track=include_track)})
            elif parsed.path == "/api/simulator-preview":
                include_track = query.get("with_track", ["0"])[0] in {"1", "true", "yes"}
                self._send_json({"preview": state.simulator_preview(include_track=include_track)})
            elif parsed.path == "/api/replay":
                self._send_json({"replay": state.training_replay()})
            elif parsed.path == "/api/interactive/state":
                self._send_json(state.interactive.status())
            else:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"未知接口：{parsed.path}")
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))

    def _require_state(self) -> WorkbenchState:
        if WORKBENCH_STATE is None:
            raise RuntimeError("工作台状态尚未初始化。")
        return WORKBENCH_STATE

    def _read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            return {}
        raw_body = self.rfile.read(content_length)
        if not raw_body:
            return {}
        return json.loads(raw_body.decode("utf-8"))

    def _serve_static(self, path: str) -> None:
        normalized = path.strip("/") or "index.html"
        file_path = (STATIC_DIR / normalized).resolve()
        if not _is_within(file_path, STATIC_DIR) or not file_path.exists() or file_path.is_dir():
            file_path = STATIC_DIR / "index.html"

        if file_path.suffix.lower() == ".html":
            html = file_path.read_text(encoding="utf-8")
            payload = html.replace(STATIC_VERSION_TOKEN, _static_version()).encode("utf-8")
        else:
            payload = file_path.read_bytes()
        content_type, _ = mimetypes.guess_type(str(file_path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(data)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="冰船 AI 工作台服务。只启动网页与 Python 端，不再自动启动 Java 模拟器。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_WORKBENCH_PORT)
    parser.add_argument("--sim-host", default=DEFAULT_SIM_HOST)
    parser.add_argument("--sim-port", type=int, default=DEFAULT_SIM_PORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    publish_host = "127.0.0.1" if args.host in {"0.0.0.0", "::", ""} else args.host
    global WORKBENCH_STATE
    WORKBENCH_STATE = WorkbenchState(
        simulator_host=args.sim_host,
        simulator_port=args.sim_port,
        workbench_url=f"http://{publish_host}:{args.port}",
    )
    server = ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    print(f"工作台已启动：http://{args.host}:{args.port}")
    print(f"模拟器地址：{args.sim_host}:{args.sim_port}")
    print("注意：Java 模拟器需要手动启动，Python 端不会再自动拉起。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if WORKBENCH_STATE is not None:
            WORKBENCH_STATE.training.stop()
            WORKBENCH_STATE.interactive.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
