from __future__ import annotations

import json
import socket
import struct
from typing import Any


class BoatSimClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 45999, timeout: float = 30.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._batch_binary_supported: bool | None = None

    def close(self) -> None:
        self._sock.close()

    def init(self) -> dict[str, Any]:
        return self._request({"cmd": "INIT"})

    def load_track(self, path: str) -> dict[str, Any]:
        return self._request({"cmd": "LOAD_TRACK", "path": path})

    def set_net_profile(self, path: str) -> dict[str, Any]:
        return self._request({"cmd": "SET_NET_PROFILE", "path": path})

    def reset(self, mask: list[bool] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "RESET"}
        if mask is not None:
            payload["mask"] = mask
        return self._request(payload)

    def reset_batch_binary(self, mask: list[bool] | None = None) -> bytearray | dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "RESET_BATCH_BIN"}
        if mask is not None:
            payload["mask"] = mask
        return self._request_batch(payload, fallback_payload={"cmd": "RESET", **({"mask": mask} if mask is not None else {})})

    def reset_single(self, env_index: int = 0, debug: bool = True) -> dict[str, Any]:
        return self._request({"cmd": "RESET_SINGLE", "env_index": env_index, "debug": debug})

    def step(self, actions: list[int]) -> dict[str, Any]:
        return self._request({"cmd": "STEP_BATCH", "actions": actions})

    def step_batch_binary(self, actions: list[int]) -> bytearray | dict[str, Any]:
        return self._request_batch(
            {"cmd": "STEP_BATCH_BIN", "actions": actions},
            fallback_payload={"cmd": "STEP_BATCH", "actions": actions},
        )

    def step_single(self, action: int, env_index: int = 0, ticks: int = 1, debug: bool = True) -> dict[str, Any]:
        return self._request(
            {
                "cmd": "STEP_SINGLE",
                "env_index": env_index,
                "action": action,
                "ticks": ticks,
                "debug": debug,
            }
        )

    def get_state(self, env_index: int = 0, debug: bool = True) -> dict[str, Any]:
        return self._request({"cmd": "GET_STATE", "env_index": env_index, "debug": debug})

    def get_track_meta(self) -> dict[str, Any]:
        return self._request({"cmd": "GET_TRACK_META"})

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._request_frame(payload)
        if isinstance(response, (bytes, bytearray)):
            raise RuntimeError("Expected JSON response, received binary frame")
        if not response.get("ok", False):
            raise RuntimeError(response.get("error", "unknown simulator error"))
        return response

    def _request_batch(self, payload: dict[str, Any], *, fallback_payload: dict[str, Any]) -> bytearray | dict[str, Any]:
        if self._batch_binary_supported is False:
            return self._request(fallback_payload)
        response = self._request_frame(payload)
        if isinstance(response, (bytes, bytearray)):
            self._batch_binary_supported = True
            return response
        if not response.get("ok", False):
            error = response.get("error", "unknown simulator error")
            if self._batch_binary_supported is not False and "Unknown command" in str(error):
                self._batch_binary_supported = False
                return self._request(fallback_payload)
            raise RuntimeError(error)
        self._batch_binary_supported = False
        return response

    def _request_frame(self, payload: dict[str, Any]) -> bytearray | dict[str, Any]:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._sock.sendall(struct.pack(">I", len(encoded)))
        self._sock.sendall(encoded)
        return self._recv_response()

    def _recv_response(self) -> bytearray | dict[str, Any]:
        header = self._recv_exact(4)
        length = struct.unpack(">I", header)[0]
        payload = self._recv_exact(length)
        if payload.startswith(b"BT01"):
            return payload
        return json.loads(payload.decode("utf-8"))

    def _recv_exact(self, size: int) -> bytearray:
        chunks = bytearray()
        while len(chunks) < size:
            chunk = self._sock.recv(size - len(chunks))
            if not chunk:
                raise ConnectionError("socket closed while receiving data")
            chunks.extend(chunk)
        return chunks
