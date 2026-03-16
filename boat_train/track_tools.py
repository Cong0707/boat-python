from __future__ import annotations

import copy
import math
from typing import Any

VALID_TILE_TYPES = {".", "#", "I", "P", "B", "~", " "}


def create_blank_track(width: int = 256, height: int = 256, *, tile_size: float = 1.0) -> dict[str, Any]:
    width = max(8, int(width))
    height = max(8, int(height))
    rows: list[str] = []
    for z in range(height):
        if z == 0 or z == height - 1:
            rows.append("#" * width)
        else:
            rows.append("#" + "." * (width - 2) + "#")

    center_x = width / 2.0
    center_z = height / 2.0
    return {
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "tiles": rows,
        "spawn": {"x": center_x, "z": center_z, "yaw_deg": 0.0},
        "spawn_set": [{"x": center_x, "z": center_z, "yaw_deg": 0.0}],
        "goal": {"x": center_x + 8.0, "z": center_z, "radius": 2.0},
        "checkpoints": [],
        "centerline": [[center_x, center_z], [center_x + 8.0, center_z]],
        "reward_config": {
            "progress_scale": 12.0,
            "time_penalty": 0.01,
            "wall_penalty": 0.05,
            "conflict_action_penalty": 0.05,
            "yaw_speed_penalty": 0.01,
            "yaw_speed_limit": 18.0,
            "checkpoint_reward": 2.0,
            "goal_reward": 12.0,
            "stagnation_penalty": -1.0,
            "max_stagnation_steps": 80,
            "speed_reward_scale": 0.12,
            "center_reward_scale": 0.08,
            "center_reward_radius": 6.5,
            "reverse_penalty_scale": 0.35,
            "stop_penalty": 0.05,
            "stop_speed_threshold": 0.05,
            "spin_penalty_scale": 0.45,
            "spin_speed_threshold": 0.16,
            "spin_loop_straight_limit": 2,
            "spin_loop_curve_limit": 4,
            "heading_penalty_scale": 1.2,
            "heading_penalty_start_deg": 20.0,
            "u_turn_penalty_scale": 1.6,
            "straight_turn_penalty_scale": 3.5,
            "straight_turn_speed_threshold": 0.04,
            "straight_turn_angle_deg": 12.0,
        },
        "episode_limit": 1200,
    }


def create_loop_track(width: int = 256, height: int = 256, *, tile_size: float = 1.0) -> dict[str, Any]:
    track = create_blank_track(width, height, tile_size=tile_size)
    width = track["width"]
    height = track["height"]
    lane_half_width = max(3, min(width, height) // 18)
    margin = max(4, lane_half_width + 4)

    rows = [list(row) for row in track["tiles"]]
    left = margin
    right = width - margin - 1
    top = margin
    bottom = height - margin - 1

    for z in range(top - lane_half_width, bottom + lane_half_width + 1):
        for x in range(left - lane_half_width, right + lane_half_width + 1):
            if 0 < z < height - 1 and 0 < x < width - 1:
                on_horizontal = top - lane_half_width <= z <= top + lane_half_width or bottom - lane_half_width <= z <= bottom + lane_half_width
                on_vertical = left - lane_half_width <= x <= left + lane_half_width or right - lane_half_width <= x <= right + lane_half_width
                if on_horizontal or on_vertical:
                    rows[z][x] = "B"

    track["tiles"] = ["".join(row) for row in rows]
    spawn_x = float(left + 1)
    spawn_z = float(top)
    track["spawn"] = {"x": spawn_x + 0.5, "z": spawn_z + 0.5, "yaw_deg": 90.0}
    track["spawn_set"] = [
        {"x": spawn_x + 0.5, "z": spawn_z + 0.5, "yaw_deg": 90.0},
        {"x": spawn_x + 1.5, "z": spawn_z + 0.5, "yaw_deg": 90.0},
        {"x": spawn_x + 2.5, "z": spawn_z + 0.5, "yaw_deg": 90.0},
    ]
    track["goal"] = {"x": float(right) + 0.5, "z": float(bottom) + 0.5, "radius": max(2.0, lane_half_width * 0.75)}
    track["checkpoints"] = [
        {"x": float(right) + 0.5, "z": float(top) + 0.5, "radius": max(2.0, lane_half_width * 0.75), "reward": 2.0},
        {"x": float(right) + 0.5, "z": float(bottom) + 0.5, "radius": max(2.0, lane_half_width * 0.75), "reward": 2.0},
        {"x": float(left) + 0.5, "z": float(bottom) + 0.5, "radius": max(2.0, lane_half_width * 0.75), "reward": 2.0},
    ]
    track["centerline"] = [
        [float(left) + 0.5, float(top) + 0.5],
        [float(right) + 0.5, float(top) + 0.5],
        [float(right) + 0.5, float(bottom) + 0.5],
        [float(left) + 0.5, float(bottom) + 0.5],
        [float(left) + 0.5, float(top + lane_half_width) + 0.5],
    ]
    track["episode_limit"] = max(1800, 8 * max(width, height))
    return track


def clone_track(track: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(track)


def normalize_track(track: dict[str, Any]) -> dict[str, Any]:
    normalized = clone_track(track)
    width = max(1, int(normalized.get("width", 0)))
    height = max(1, int(normalized.get("height", 0)))
    normalized["width"] = width
    normalized["height"] = height
    normalized["tile_size"] = float(normalized.get("tile_size", 1.0))

    centerline = []
    for point in normalized.get("centerline") or []:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            centerline.append([float(point[0]), float(point[1])])
    normalized["centerline"] = centerline

    generated_layout = _normalize_generated_layout(normalized.get("generated_layout"))
    if generated_layout is not None:
        normalized["generated_layout"] = generated_layout

    rows = _materialize_generated_layout(width, height, centerline, generated_layout)
    if rows is None:
        rows = list(normalized.get("tiles", []))
    if not rows:
        rows = create_blank_track(width, height)["tiles"]
    fixed_rows: list[str] = []
    for z in range(height):
        row = rows[z] if z < len(rows) else "." * width
        row = str(row)
        if len(row) < width:
            row = row + "." * (width - len(row))
        elif len(row) > width:
            row = row[:width]
        fixed_rows.append("".join(_normalize_tile_symbol(char) for char in row))
    normalized["tiles"] = fixed_rows

    spawn = normalized.get("spawn") or {}
    normalized["spawn"] = {
        "x": float(spawn.get("x", width / 2.0)),
        "z": float(spawn.get("z", height / 2.0)),
        "yaw_deg": float(spawn.get("yaw_deg", 0.0)),
    }

    spawn_set = normalized.get("spawn_set") or [normalized["spawn"]]
    normalized["spawn_set"] = [
        {
            "x": float(item.get("x", normalized["spawn"]["x"])),
            "z": float(item.get("z", normalized["spawn"]["z"])),
            "yaw_deg": float(item.get("yaw_deg", normalized["spawn"]["yaw_deg"])),
        }
        for item in spawn_set
    ]
    if not normalized["spawn_set"]:
        normalized["spawn_set"] = [normalized["spawn"]]

    goal = normalized.get("goal") or {}
    normalized["goal"] = {
        "x": float(goal.get("x", width / 2.0 + 8.0)),
        "z": float(goal.get("z", height / 2.0)),
        "radius": max(0.25, float(goal.get("radius", 2.0))),
    }

    checkpoints = []
    for item in normalized.get("checkpoints") or []:
        checkpoints.append(
            {
                "x": float(item.get("x", 0.0)),
                "z": float(item.get("z", 0.0)),
                "radius": max(0.25, float(item.get("radius", 2.0))),
                "reward": float(item.get("reward", 2.0)),
            }
        )
    normalized["checkpoints"] = checkpoints

    reward_config = normalized.get("reward_config") or {}
    normalized["reward_config"] = {
        "progress_scale": float(reward_config.get("progress_scale", 12.0)),
        "time_penalty": float(reward_config.get("time_penalty", 0.01)),
        "wall_penalty": float(reward_config.get("wall_penalty", 0.05)),
        "conflict_action_penalty": max(0.0, float(reward_config.get("conflict_action_penalty", 0.05))),
        "yaw_speed_penalty": max(0.0, float(reward_config.get("yaw_speed_penalty", 0.01))),
        "yaw_speed_limit": max(0.0, float(reward_config.get("yaw_speed_limit", 18.0))),
        "checkpoint_reward": float(reward_config.get("checkpoint_reward", 2.0)),
        "goal_reward": float(reward_config.get("goal_reward", 12.0)),
        "stagnation_penalty": float(reward_config.get("stagnation_penalty", -1.0)),
        "max_stagnation_steps": max(1, int(reward_config.get("max_stagnation_steps", 80))),
        "speed_reward_scale": max(0.0, float(reward_config.get("speed_reward_scale", 0.12))),
        "center_reward_scale": max(0.0, float(reward_config.get("center_reward_scale", 0.08))),
        "center_reward_radius": max(0.0, float(reward_config.get("center_reward_radius", 6.5))),
        "reverse_penalty_scale": max(0.0, float(reward_config.get("reverse_penalty_scale", 0.35))),
        "stop_penalty": max(0.0, float(reward_config.get("stop_penalty", 0.05))),
        "stop_speed_threshold": max(0.0, float(reward_config.get("stop_speed_threshold", 0.05))),
        "spin_penalty_scale": max(0.0, float(reward_config.get("spin_penalty_scale", 0.45))),
        "spin_speed_threshold": max(0.0, float(reward_config.get("spin_speed_threshold", 0.16))),
        "spin_loop_straight_limit": max(1, int(reward_config.get("spin_loop_straight_limit", 2))),
        "spin_loop_curve_limit": max(1, int(reward_config.get("spin_loop_curve_limit", 4))),
        "heading_penalty_scale": max(0.0, float(reward_config.get("heading_penalty_scale", 1.2))),
        "heading_penalty_start_deg": max(0.0, float(reward_config.get("heading_penalty_start_deg", 20.0))),
        "u_turn_penalty_scale": max(0.0, float(reward_config.get("u_turn_penalty_scale", 1.6))),
        "straight_turn_penalty_scale": max(0.0, float(reward_config.get("straight_turn_penalty_scale", 3.5))),
        "straight_turn_speed_threshold": max(0.0, float(reward_config.get("straight_turn_speed_threshold", 0.04))),
        "straight_turn_angle_deg": max(0.0, float(reward_config.get("straight_turn_angle_deg", 12.0))),
    }
    normalized["episode_limit"] = max(1, int(normalized.get("episode_limit", 1200)))
    return normalized


def validate_track(track: dict[str, Any]) -> dict[str, list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    normalized = normalize_track(track)
    width = normalized["width"]
    height = normalized["height"]
    rows = normalized["tiles"]

    if width < 8 or height < 8:
        warnings.append("赛道尺寸过小，训练效果可能较差。")
    if width > 512 or height > 512:
        warnings.append("赛道尺寸较大，浏览器编辑和预览可能会更卡。")

    for z, row in enumerate(rows):
        if len(row) != width:
            errors.append(f"第 {z} 行宽度不匹配。")
        invalid_chars = sorted({char for char in row if char not in VALID_TILE_TYPES})
        if invalid_chars:
            errors.append(f"第 {z} 行包含非法地块：{''.join(invalid_chars)}")

    if not normalized["spawn_set"]:
        errors.append("spawn_set 至少需要包含一个出生点。")

    if len(normalized["centerline"]) < 2:
        warnings.append("centerline 少于 2 个点，进度将退化为到终点的距离。")
    if normalized.get("generated_layout") and len(normalized["centerline"]) < 2:
        errors.append("generated_layout 需要至少 2 个 centerline 点。")

    if not _inside_bounds(normalized["goal"]["x"], normalized["goal"]["z"], width, height):
        warnings.append("goal 超出了赛道边界。")

    for label, point in [("spawn", normalized["spawn"])] + [(f"spawn_set[{i}]", item) for i, item in enumerate(normalized["spawn_set"])]:
        if not _inside_bounds(point["x"], point["z"], width, height):
            warnings.append(f"{label} 超出了赛道边界。")

    for i, checkpoint in enumerate(normalized["checkpoints"]):
        if not _inside_bounds(checkpoint["x"], checkpoint["z"], width, height):
            warnings.append(f"checkpoint[{i}] 超出了赛道边界。")
        if checkpoint["radius"] <= 0.0:
            errors.append(f"checkpoint[{i}] 的半径必须大于 0。")

    for i, point in enumerate(normalized["centerline"]):
        if not _inside_bounds(point[0], point[1], width, height):
            warnings.append(f"centerline[{i}] 超出了赛道边界。")

    return {"errors": errors, "warnings": warnings}


def _inside_bounds(x: float, z: float, width: int, height: int) -> bool:
    return math.isfinite(x) and math.isfinite(z) and 0.0 <= x < width and 0.0 <= z < height


def _normalize_tile_symbol(symbol: str) -> str:
    if symbol == "P":
        return "I"
    if symbol == " ":
        return "."
    return symbol if symbol in VALID_TILE_TYPES else "."


def _normalize_generated_layout(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    return {
        "type": str(value.get("type", "polyline_road")),
        "road_half_width": max(0.0, float(value.get("road_half_width", 7.0))),
        "road_tile": _normalize_tile_symbol(str(value.get("road_tile", "B"))[:1] or "B"),
        "fill_tile": _normalize_tile_symbol(str(value.get("fill_tile", "#"))[:1] or "#"),
    }


def _materialize_generated_layout(
    width: int,
    height: int,
    centerline: list[list[float]],
    generated_layout: dict[str, Any] | None,
) -> list[str] | None:
    if not generated_layout:
        return None
    if generated_layout.get("type") != "polyline_road":
        return None
    if len(centerline) < 2:
        return None

    road_half_width = float(generated_layout.get("road_half_width", 7.0))
    road_tile = _normalize_tile_symbol(str(generated_layout.get("road_tile", "B"))[:1] or "B")
    fill_tile = _normalize_tile_symbol(str(generated_layout.get("fill_tile", "#"))[:1] or "#")
    rows: list[str] = []
    for z in range(height):
        row_chars: list[str] = []
        world_z = z + 0.5
        for x in range(width):
            world_x = x + 0.5
            on_road = any(
                _distance_to_segment(
                    world_x,
                    world_z,
                    float(point_a[0]),
                    float(point_a[1]),
                    float(point_b[0]),
                    float(point_b[1]),
                )
                <= road_half_width
                for point_a, point_b in zip(centerline, centerline[1:])
            )
            row_chars.append(road_tile if on_road else fill_tile)
        rows.append("".join(row_chars))
    return rows


def _distance_to_segment(px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> float:
    abx = bx - ax
    abz = bz - az
    ab_length_squared = abx * abx + abz * abz
    if ab_length_squared <= 1.0e-9:
        return math.hypot(px - ax, pz - az)
    t = ((px - ax) * abx + (pz - az) * abz) / ab_length_squared
    clamped = max(0.0, min(1.0, t))
    qx = ax + clamped * abx
    qz = az + clamped * abz
    return math.hypot(px - qx, pz - qz)
