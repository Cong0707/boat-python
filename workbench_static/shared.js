"use strict";

(() => {
  const DRAFT_KEY = "boat_workbench_editor_draft_v2";
  const LEGACY_DRAFT_KEYS = ["boat_workbench_editor_draft_v1"];
  const DRAFT_FORMAT = 4;
  const PATCH_TILE_COLORS = {
    ".": "#e8dcc5",
    "#": "#293038",
    "I": "#79c0ff",
    "B": "#4d9dff",
    "~": "#2c7f93",
  };
  const LEGACY_REWARD_UPGRADES = {
    speed_reward_scale: 0.12,
    center_reward_scale: 0.08,
    center_reward_radius: 6.5,
    reverse_penalty_scale: 0.35,
    stop_penalty: 0.05,
    stop_speed_threshold: 0.05,
    spin_penalty_scale: 0.45,
    spin_speed_threshold: 0.16,
    spin_loop_straight_limit: 2,
    spin_loop_curve_limit: 4,
    heading_penalty_scale: 1.2,
    heading_penalty_start_deg: 20.0,
    u_turn_penalty_scale: 1.6,
    straight_turn_penalty_scale: 3.5,
    straight_turn_speed_threshold: 0.04,
    straight_turn_angle_deg: 12.0,
  };

  function apiJson(method, path, body) {
    return fetch(path, {
      method,
      cache: "no-store",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : null,
    }).then(async (response) => {
      const payload = await response.json().catch(() => ({}));
      if (!response.ok || payload.error) {
        throw new Error(payload.error || `${response.status} ${response.statusText}`);
      }
      return payload;
    });
  }

  function apiGet(path) {
    return apiJson("GET", path, null);
  }

  function cloneValue(value) {
    return JSON.parse(JSON.stringify(value));
  }

  function toNumber(value, fallback) {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : fallback;
  }

  function formatNumber(value, digits) {
    return Number(value).toFixed(digits);
  }

  function formatMaybeNumber(value, digits) {
    return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "-";
  }

  function formatError(error) {
    return error instanceof Error ? error.message : String(error);
  }

  function actionMaskLabel(mask) {
    const value = Math.max(0, Math.round(toNumber(mask, 0)));
    const parts = [];
    if (value & 1) {
      parts.push("W");
    }
    if (value & 2) {
      parts.push("S");
    }
    if (value & 4) {
      parts.push("A");
    }
    if (value & 8) {
      parts.push("D");
    }
    return parts.length ? `${parts.join("")}${hasConflictingActionMask(value) ? " [冲突]" : ""} (${value})` : `- (${value})`;
  }

  function hasConflictingActionMask(mask) {
    const value = Math.max(0, Math.round(toNumber(mask, 0)));
    return ((value & 1) !== 0 && (value & 2) !== 0) || ((value & 4) !== 0 && (value & 8) !== 0);
  }

  function setStatusPill(element, text, statusClass) {
    if (!element) {
      return;
    }
    element.textContent = text;
    element.classList.remove("running", "idle");
    element.classList.add(statusClass);
  }

  function updateStatusPills(status, elements) {
    const simulator = status && status.simulator ? status.simulator : null;
    const training = status && status.training ? status.training : null;
    const interactive = status && status.interactive ? status.interactive : null;
    const simulatorTarget = simulator ? `${simulator.host}:${simulator.port}` : "-";
    const simulatorOccupiedByTraining = Boolean(simulator && !simulator.running && training && training.running);
    const simulatorOccupiedByInteractive = Boolean(
      simulator && !simulator.running && interactive && interactive.active && !simulatorOccupiedByTraining
    );
    setStatusPill(
      elements.simulator,
      simulator && simulator.running
        ? `模拟器：已连接 ${simulatorTarget}`
        : simulatorOccupiedByTraining
          ? `模拟器：训练占用 ${simulatorTarget}`
          : simulatorOccupiedByInteractive
            ? `模拟器：交互占用 ${simulatorTarget}`
            : `模拟器：未连接 ${simulatorTarget}`,
      simulator && simulator.running
        ? "running"
        : (simulatorOccupiedByTraining || simulatorOccupiedByInteractive)
          ? "running"
          : "idle"
    );
    setStatusPill(
      elements.training,
      training && training.running ? `训练：运行中 pid ${training.pid}` : "训练：空闲",
      training && training.running ? "running" : "idle"
    );
    setStatusPill(
      elements.interactive,
      interactive && interactive.active ? "交互：进行中" : "交互：空闲",
      interactive && interactive.active ? "running" : "idle"
    );
  }

  function saveDraftTrack(track, path) {
    try {
      localStorage.setItem(DRAFT_KEY, JSON.stringify({
        track,
        path: path || "",
        updated_at: Date.now(),
        draft_format: DRAFT_FORMAT,
      }));
      return true;
    } catch {
      return false;
    }
  }

  function loadDraftTrack() {
    try {
      const keys = [DRAFT_KEY, ...LEGACY_DRAFT_KEYS];
      for (const key of keys) {
        const raw = localStorage.getItem(key);
        if (!raw) {
          continue;
        }
        const payload = JSON.parse(raw);
        if (!payload || typeof payload !== "object" || !payload.track) {
          continue;
        }
        const upgraded = upgradeDraftPayload(payload);
        if (key !== DRAFT_KEY || upgraded !== payload) {
          saveDraftTrack(upgraded.track, upgraded.path || "");
          if (key !== DRAFT_KEY) {
            localStorage.removeItem(key);
          }
        }
        return upgraded;
      }
      return null;
    } catch {
      return null;
    }
  }

  function clearDraftTrack() {
    try {
      localStorage.removeItem(DRAFT_KEY);
      for (const key of LEGACY_DRAFT_KEYS) {
        localStorage.removeItem(key);
      }
    } catch {
      return;
    }
  }

  function upgradeDraftPayload(payload) {
    if ((payload.draft_format || 0) >= DRAFT_FORMAT) {
      return payload;
    }
    const track = cloneValue(payload.track || {});
    const rewardConfig = track.reward_config && typeof track.reward_config === "object"
      ? cloneValue(track.reward_config)
      : {};
    for (const [key, value] of Object.entries(LEGACY_REWARD_UPGRADES)) {
      if (!Object.prototype.hasOwnProperty.call(rewardConfig, key) || Number(rewardConfig[key]) === 0) {
        rewardConfig[key] = value;
      }
    }
    track.reward_config = rewardConfig;
    return {
      ...payload,
      track,
      draft_format: DRAFT_FORMAT,
    };
  }

  function drawPatchCanvas(ctx, canvas, grid, options = {}) {
    if (isScanObservation(grid, options)) {
      drawScanCanvas(ctx, canvas, grid, options);
      return;
    }
    if (options.track && options.boat) {
      drawTrackPatchCanvas(ctx, canvas, grid, options);
      return;
    }
    drawPatchGridCanvas(ctx, canvas, grid, options);
  }

  function isScanObservation(grid, options = {}) {
    if (typeof options.observationLayout === "string" && options.observationLayout.startsWith("scan_")) {
      return true;
    }
    const gridHeight = Number(options.gridHeight || 0);
    const gridWidth = Number(options.gridWidth || 0);
    return gridHeight === 1 && gridWidth >= 180;
  }

  function drawScanCanvas(ctx, canvas, grid, options = {}) {
    const width = canvas.width;
    const height = canvas.height;
    const scanRow = Array.isArray(grid) && Array.isArray(grid[0]) && Array.isArray(grid[0][0]) ? grid[0][0] : null;
    if (!Array.isArray(scanRow) || !scanRow.length) {
      clearPatchCanvas(ctx, canvas, options.title || "暂无扫描观测");
      return;
    }
    const maxDistance = Math.max(1, Number(options.scanMaxDistance || 50));
    const forwardMarkerValue = Number.isFinite(Number(options.forwardMarkerValue)) ? Number(options.forwardMarkerValue) : 51;
    const rearMarkerValue = Number.isFinite(Number(options.rearMarkerValue)) ? Number(options.rearMarkerValue) : -1;
    const centerX = width * 0.5;
    const centerY = height * 0.5;
    const radius = Math.min(width, height) * 0.38;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#121820";
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (const ratio of [0.33, 0.66, 1.0]) {
      ctx.beginPath();
      ctx.arc(centerX, centerY, radius * ratio, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(centerX, centerY - radius);
    ctx.lineTo(centerX, centerY + radius);
    ctx.moveTo(centerX - radius, centerY);
    ctx.lineTo(centerX + radius, centerY);
    ctx.stroke();

    ctx.strokeStyle = "rgba(123, 214, 255, 0.92)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    scanRow.forEach((rawValue, index) => {
      const numeric = Number(rawValue);
      const distance = numeric >= 0 && numeric <= maxDistance ? numeric : maxDistance;
      const angle = (index / scanRow.length) * Math.PI * 2 - Math.PI;
      const scaled = (distance / maxDistance) * radius;
      const x = centerX + Math.sin(angle) * scaled;
      const y = centerY - Math.cos(angle) * scaled;
      if (index === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.closePath();
    ctx.stroke();

    for (let index = 0; index < scanRow.length; index += 1) {
      const numeric = Number(scanRow[index]);
      if (numeric !== forwardMarkerValue && numeric !== rearMarkerValue) {
        continue;
      }
      const angle = (index / scanRow.length) * Math.PI * 2 - Math.PI;
      const markerColor = numeric === forwardMarkerValue ? "#5edc79" : "#e15a5a";
      const inner = radius * 0.1;
      const outer = radius * 1.05;
      ctx.strokeStyle = markerColor;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(centerX + Math.sin(angle) * inner, centerY - Math.cos(angle) * inner);
      ctx.lineTo(centerX + Math.sin(angle) * outer, centerY - Math.cos(angle) * outer);
      ctx.stroke();
    }

    ctx.fillStyle = "rgba(255,255,255,0.86)";
    ctx.font = "12px Consolas, monospace";
    ctx.fillText(`前=${forwardMarkerValue}`, 12, 18);
    ctx.fillText(`后=${rearMarkerValue}`, 12, 34);
    ctx.fillText(`墙距 0-${maxDistance}`, 12, 50);
  }

  function drawPatchGridCanvas(ctx, canvas, grid, options = {}) {
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#1a2027";
    ctx.fillRect(0, 0, width, height);
    if (!Array.isArray(grid) || !grid.length || !Array.isArray(grid[0]) || !grid[0].length) {
      clearPatchCanvas(ctx, canvas, options.title || "暂无观测");
      return;
    }
    const cells = grid[0].length;
    const cellSize = Math.min(width, height) / cells;
    for (let row = 0; row < cells; row += 1) {
      for (let col = 0; col < cells; col += 1) {
        const solid = channelAt(grid, 0, row, col);
        const ice = channelAt(grid, 1, row, col);
        const water = channelAt(grid, 2, row, col);
        const checkpoint = channelAt(grid, 3, row, col);
        const goal = channelAt(grid, 4, row, col);
        const route = channelAt(grid, 5, row, col);
        const color = blendPatchColor(solid, ice, water);
        ctx.fillStyle = color;
        ctx.fillRect(col * cellSize, row * cellSize, cellSize + 0.5, cellSize + 0.5);
        if (route > 0.05) {
          ctx.fillStyle = toRgba(61, 184, 120, 0.12 + 0.45 * clamp01(route));
          ctx.fillRect(col * cellSize + 1.5, row * cellSize + 1.5, cellSize - 3, cellSize - 3);
        }
        if (checkpoint > 0.05) {
          ctx.strokeStyle = toRgba(208, 97, 42, 0.2 + 0.7 * clamp01(checkpoint));
          ctx.lineWidth = 2;
          ctx.strokeRect(col * cellSize + 2, row * cellSize + 2, cellSize - 4, cellSize - 4);
        }
        if (goal > 0.05) {
          ctx.strokeStyle = toRgba(45, 127, 73, 0.25 + 0.7 * clamp01(goal));
          ctx.lineWidth = 3;
          ctx.strokeRect(col * cellSize + 2, row * cellSize + 2, cellSize - 4, cellSize - 4);
        }
      }
    }
    const boatColRatio = Number.isFinite(options.boatColRatio) ? Number(options.boatColRatio) : 0.5;
    const boatRowRatio = Number.isFinite(options.boatRowRatio) ? Number(options.boatRowRatio) : 0.5;
    const center = {
      x: cells * cellSize * boatColRatio,
      y: cells * cellSize * boatRowRatio,
    };
    ctx.beginPath();
    ctx.fillStyle = options.accent || "#ffffff";
    ctx.arc(center.x, center.y, Math.max(4, cellSize * 0.28), 0, Math.PI * 2);
    ctx.fill();
    if (Number.isFinite(options.yawDeg)) {
      const headingRad = Math.PI * 0.5 - (Number(options.yawDeg) * Math.PI) / 180.0;
      const arrowLength = Math.max(12, cellSize * 1.15);
      ctx.beginPath();
      ctx.moveTo(center.x, center.y);
      ctx.lineTo(center.x + Math.cos(headingRad) * arrowLength, center.y - Math.sin(headingRad) * arrowLength);
      ctx.strokeStyle = options.accent || "#ffffff";
      ctx.lineWidth = Math.max(2, cellSize * 0.14);
      ctx.stroke();
    }
  }

  function drawTrackPatchCanvas(ctx, canvas, grid, options = {}) {
    const width = canvas.width;
    const height = canvas.height;
    const track = options.track || null;
    const boat = options.boat || null;
    const rows = track && Array.isArray(track.tiles) ? track.tiles : [];
    if (!track || !boat || !rows.length) {
      drawPatchGridCanvas(ctx, canvas, grid, options);
      return;
    }

    const cells = Number.isFinite(options.gridSize) && Number(options.gridSize) > 0
      ? Number(options.gridSize)
      : (Array.isArray(grid) && grid.length && Array.isArray(grid[0]) ? grid[0].length : 17);
    const tileSize = Math.max(0.1, Number(track.tile_size || 1));
    const cellWorldSize = Math.max(tileSize, Number(options.cellWorldSize || tileSize));
    const patchWorldSize = cells * cellWorldSize;
    const margin = 18;
    const scale = Math.max(1, Math.min((width - margin * 2) / patchWorldSize, (height - margin * 2) / patchWorldSize));
    const boatColRatio = Number.isFinite(options.boatColRatio) ? Number(options.boatColRatio) : 0.5;
    const boatRowRatio = Number.isFinite(options.boatRowRatio) ? Number(options.boatRowRatio) : 0.5;
    const centerX = width * boatColRatio;
    const centerY = height * boatRowRatio;
    const yawRad = (Number(options.yawDeg ?? boat.yaw_deg ?? 0) * Math.PI) / 180.0;
    const halfWorldExtent = patchWorldSize * 0.75 + tileSize * 3;
    const boatX = Number(boat.x || 0);
    const boatZ = Number(boat.z || 0);
    const minCellX = Math.max(0, Math.floor((boatX - halfWorldExtent) / tileSize));
    const maxCellX = Math.min(Number(track.width || 0) - 1, Math.ceil((boatX + halfWorldExtent) / tileSize));
    const minCellZ = Math.max(0, Math.floor((boatZ - halfWorldExtent) / tileSize));
    const maxCellZ = Math.min(Number(track.height || 0) - 1, Math.ceil((boatZ + halfWorldExtent) / tileSize));
    const patchPixelSize = patchWorldSize * scale;
    const left = -patchPixelSize * boatColRatio;
    const top = -patchPixelSize * boatRowRatio;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#1a2027";
    ctx.fillRect(0, 0, width, height);

    ctx.save();
    ctx.beginPath();
    ctx.rect(centerX + left, centerY + top, patchPixelSize, patchPixelSize);
    ctx.clip();
    ctx.translate(centerX, centerY);
    ctx.scale(1, -1);
    ctx.rotate(-yawRad);

    for (let cellZ = minCellZ; cellZ <= maxCellZ; cellZ += 1) {
      const row = String(rows[cellZ] || "");
      for (let cellX = minCellX; cellX <= maxCellX; cellX += 1) {
        const symbol = normalizeTrackTileSymbol(row[cellX] || ".");
        const worldLeft = (cellX * tileSize - boatX) * scale;
        const worldTop = (cellZ * tileSize - boatZ) * scale;
        ctx.fillStyle = PATCH_TILE_COLORS[symbol] || PATCH_TILE_COLORS["."];
        ctx.fillRect(worldLeft, worldTop, tileSize * scale + 0.5, tileSize * scale + 0.5);
      }
    }

    ctx.restore();

    ctx.beginPath();
    ctx.fillStyle = options.accent || "#ffffff";
    ctx.arc(centerX, centerY, Math.max(4, scale * 0.22), 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.lineTo(centerX, centerY - Math.max(14, scale * 1.3));
    ctx.strokeStyle = options.accent || "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  function clearPatchCanvas(ctx, canvas, message) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#1a2027";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "rgba(255, 255, 255, 0.82)";
    ctx.font = "14px Consolas, monospace";
    ctx.fillText(message, 14, 24);
  }

  function channelAt(grid, channel, row, col) {
    return Array.isArray(grid[channel]) &&
      Array.isArray(grid[channel][row]) &&
      Number.isFinite(grid[channel][row][col])
      ? Number(grid[channel][row][col])
      : 0;
  }

  function clamp01(value) {
    return Math.max(0, Math.min(1, Number(value) || 0));
  }

  function normalizeTrackTileSymbol(symbol) {
    if (symbol === "P") {
      return "I";
    }
    if (symbol === " ") {
      return ".";
    }
    return Object.prototype.hasOwnProperty.call(PATCH_TILE_COLORS, symbol) ? symbol : ".";
  }

  function blendPatchColor(solid, ice, water) {
    let color = [232, 220, 197];
    color = mixRgb(color, [121, 192, 255], clamp01(ice));
    color = mixRgb(color, [44, 127, 147], clamp01(water));
    color = mixRgb(color, [41, 48, 56], clamp01(solid));
    return `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
  }

  function mixRgb(fromColor, toColor, alpha) {
    const t = clamp01(alpha);
    return [
      Math.round(fromColor[0] + (toColor[0] - fromColor[0]) * t),
      Math.round(fromColor[1] + (toColor[1] - fromColor[1]) * t),
      Math.round(fromColor[2] + (toColor[2] - fromColor[2]) * t),
    ];
  }

  function toRgba(r, g, b, a) {
    return `rgba(${r}, ${g}, ${b}, ${clamp01(a)})`;
  }

  function normalizeYawDegrees(yawDeg) {
    const numeric = Number(yawDeg);
    if (!Number.isFinite(numeric)) {
      return 0;
    }
    let wrapped = numeric % 360;
    if (wrapped >= 180) {
      wrapped -= 360;
    }
    if (wrapped < -180) {
      wrapped += 360;
    }
    return wrapped;
  }

  function lerpAngleDegrees(fromYawDeg, toYawDeg, alpha) {
    const start = normalizeYawDegrees(fromYawDeg);
    const delta = normalizeYawDegrees(toYawDeg - start);
    return normalizeYawDegrees(start + delta * Math.max(0, Math.min(1, Number(alpha) || 0)));
  }

  window.WorkbenchCommon = {
    apiJson,
    apiGet,
    cloneValue,
    toNumber,
    formatNumber,
    formatMaybeNumber,
    formatError,
    actionMaskLabel,
    hasConflictingActionMask,
    updateStatusPills,
    drawPatchCanvas,
    clearPatchCanvas,
    normalizeYawDegrees,
    lerpAngleDegrees,
    saveDraftTrack,
    loadDraftTrack,
    clearDraftTrack,
  };
})();
