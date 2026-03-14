"use strict";

(() => {
  const DRAFT_KEY = "boat_workbench_editor_draft_v1";

  function apiJson(method, path, body) {
    return fetch(path, {
      method,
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
    setStatusPill(
      elements.simulator,
      simulator && simulator.running ? `模拟器：已连接 ${simulatorTarget}` : `模拟器：未连接 ${simulatorTarget}`,
      simulator && simulator.running ? "running" : "idle"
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
      }));
      return true;
    } catch {
      return false;
    }
  }

  function loadDraftTrack() {
    try {
      const raw = localStorage.getItem(DRAFT_KEY);
      if (!raw) {
        return null;
      }
      const payload = JSON.parse(raw);
      if (!payload || typeof payload !== "object" || !payload.track) {
        return null;
      }
      return payload;
    } catch {
      return null;
    }
  }

  function clearDraftTrack() {
    try {
      localStorage.removeItem(DRAFT_KEY);
    } catch {
      return;
    }
  }

  function drawPatchCanvas(ctx, canvas, grid, options = {}) {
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
        let color = "#e8dcc5";
        if (solid > 0.5) {
          color = "#293038";
        } else if (water > 0.5) {
          color = "#2c7f93";
        } else if (ice > 0.5) {
          color = "#79c0ff";
        }
        ctx.fillStyle = color;
        ctx.fillRect(col * cellSize, row * cellSize, cellSize + 0.5, cellSize + 0.5);
        if (checkpoint > 0.5) {
          ctx.strokeStyle = "rgba(208, 97, 42, 0.9)";
          ctx.lineWidth = 2;
          ctx.strokeRect(col * cellSize + 2, row * cellSize + 2, cellSize - 4, cellSize - 4);
        }
        if (goal > 0.5) {
          ctx.strokeStyle = "rgba(45, 127, 73, 0.95)";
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
