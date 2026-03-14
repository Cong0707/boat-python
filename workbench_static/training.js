"use strict";

const Common = window.WorkbenchCommon;

const TILE_COLORS = {
  ".": "#ece4d4",
  "#": "#403730",
  "I": "#d8f6ff",
  "B": "#4d9dff",
  "~": "#2c7f93",
};

const dom = {
  simulatorStatus: document.getElementById("simulatorStatus"),
  trainingStatus: document.getElementById("trainingStatus"),
  interactiveStatus: document.getElementById("interactiveStatus"),
  trackSourceSelect: document.getElementById("trackSourceSelect"),
  refreshTracksButton: document.getElementById("refreshTracksButton"),
  netProfileSelect: document.getElementById("netProfileSelect"),
  trainUpdatesInput: document.getElementById("trainUpdatesInput"),
  checkpointDirInput: document.getElementById("checkpointDirInput"),
  replayEveryUpdatesInput: document.getElementById("replayEveryUpdatesInput"),
  resumeLatestCheckbox: document.getElementById("resumeLatestCheckbox"),
  startTrainingButton: document.getElementById("startTrainingButton"),
  stopTrainingButton: document.getElementById("stopTrainingButton"),
  trainingMessage: document.getElementById("trainingMessage"),
  trainingMapCanvas: document.getElementById("trainingMapCanvas"),
  mapInfo: document.getElementById("mapInfo"),
  trainingPatchCanvas: document.getElementById("trainingPatchCanvas"),
  patchInfo: document.getElementById("patchInfo"),
  trainingSummary: document.getElementById("trainingSummary"),
  replaySummary: document.getElementById("replaySummary"),
  refreshLogsButton: document.getElementById("refreshLogsButton"),
  logOutput: document.getElementById("logOutput"),
};

const state = {
  status: null,
  tracks: [],
  netProfiles: [],
  trainStatus: null,
  livePreview: null,
  replay: null,
  mapCache: null,
  pollers: {
    status: null,
    preview: null,
    replay: null,
    logs: null,
  },
  inFlight: {
    status: false,
    preview: false,
    replay: false,
    logs: false,
  },
  patchCtx: dom.trainingPatchCanvas.getContext("2d"),
  mapCtx: dom.trainingMapCanvas.getContext("2d"),
  renderHandle: null,
};

function init() {
  bindEvents();
  Common.clearPatchCanvas(state.patchCtx, dom.trainingPatchCanvas, "暂无训练预览");
  clearMapCanvas("暂无赛道预览");
  renderAll();
  startRenderLoop();
  void bootstrap();
}

function bindEvents() {
  dom.refreshTracksButton.addEventListener("click", () => {
    void refreshSources(true);
  });
  dom.startTrainingButton.addEventListener("click", () => {
    void startTraining();
  });
  dom.stopTrainingButton.addEventListener("click", () => {
    void stopTraining();
  });
  dom.refreshLogsButton.addEventListener("click", () => {
    void refreshLogs(true);
  });
}

async function bootstrap() {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSources();
    populateNetProfiles();
    await Promise.all([pollLivePreview(true), pollReplay(), refreshLogs(false)]);
  } catch (error) {
    dom.trainingMessage.textContent = `初始化失败：${Common.formatError(error)}`;
  }
  renderAll();
  startPollers();
}

function startPollers() {
  stopPollers();
  state.pollers.status = window.setInterval(() => void pollStatus(), 1000);
  state.pollers.preview = window.setInterval(() => void pollLivePreview(), 80);
  state.pollers.replay = window.setInterval(() => void pollReplay(), 1500);
  state.pollers.logs = window.setInterval(() => void refreshLogs(false), 2000);
}

function stopPollers() {
  for (const key of Object.keys(state.pollers)) {
    if (state.pollers[key]) {
      window.clearInterval(state.pollers[key]);
      state.pollers[key] = null;
    }
  }
}

async function refreshSources(showMessage) {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSources();
    populateNetProfiles();
    renderAll();
    if (showMessage) {
      dom.trainingMessage.textContent = "赛道与配置列表已刷新。";
    }
  } catch (error) {
    if (showMessage) {
      dom.trainingMessage.textContent = `刷新失败：${Common.formatError(error)}`;
    }
  }
}

async function pollStatus() {
  if (state.inFlight.status) {
    return;
  }
  state.inFlight.status = true;
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSources();
    populateNetProfiles();
    renderAll();
  } catch (error) {
    console.error(error);
  } finally {
    state.inFlight.status = false;
  }
}

async function pollLivePreview(includeTrack = false) {
  if (state.inFlight.preview) {
    return;
  }
  state.inFlight.preview = true;
  try {
    let payload = await Common.apiGet(includeTrack ? "/api/live-preview?with_track=1" : "/api/live-preview");
    let preview = payload.preview || null;
    if (preview && !preview.track && !(state.livePreview && state.livePreview.track) && !includeTrack) {
      payload = await Common.apiGet("/api/live-preview?with_track=1");
      preview = payload.preview || preview;
    }
    if (preview && !preview.track && state.livePreview && state.livePreview.track) {
      preview.track = state.livePreview.track;
    }
    state.livePreview = preview;
    renderAll();
  } catch (error) {
    console.error(error);
  } finally {
    state.inFlight.preview = false;
  }
}

async function pollReplay() {
  if (state.inFlight.replay) {
    return;
  }
  state.inFlight.replay = true;
  try {
    const payload = await Common.apiGet("/api/replay");
    state.replay = payload.replay || null;
    renderAll();
  } catch (error) {
    console.error(error);
  } finally {
    state.inFlight.replay = false;
  }
}

async function refreshLogs(manual) {
  if (state.inFlight.logs) {
    return;
  }
  if (!manual && !(state.trainStatus && state.trainStatus.running)) {
    return;
  }
  state.inFlight.logs = true;
  try {
    const payload = await Common.apiGet("/api/train/logs");
    dom.logOutput.textContent = payload.logs || "(暂无日志)";
    dom.logOutput.scrollTop = dom.logOutput.scrollHeight;
  } catch (error) {
    if (manual) {
      dom.logOutput.textContent = `读取日志失败：${Common.formatError(error)}`;
    }
  } finally {
    state.inFlight.logs = false;
  }
}

function applyStatus(status) {
  state.status = status;
  state.trainStatus = status.training || null;
  state.tracks = status.tracks || [];
  state.netProfiles = status.net_profiles || [];
  if (state.trainStatus && state.trainStatus.checkpoint_dir) {
    dom.checkpointDirInput.value = state.trainStatus.checkpoint_dir;
  }
  const lastOptions = state.trainStatus && state.trainStatus.last_args ? state.trainStatus.last_args.options || {} : {};
  if (lastOptions.resume_latest !== undefined) {
    dom.resumeLatestCheckbox.checked = Boolean(lastOptions.resume_latest);
  }
  Common.updateStatusPills(status, {
    simulator: dom.simulatorStatus,
    training: dom.trainingStatus,
    interactive: dom.interactiveStatus,
  });
}

function populateTrackSources() {
  const previousValue = dom.trackSourceSelect.value;
  const draft = Common.loadDraftTrack();
  dom.trackSourceSelect.innerHTML = "";
  if (draft) {
    const option = document.createElement("option");
    option.value = "__editor_draft__";
    option.textContent = draft.path ? `编辑器草稿（${draft.path}）` : "编辑器草稿（未保存）";
    dom.trackSourceSelect.appendChild(option);
  }
  for (const path of state.tracks) {
    const option = document.createElement("option");
    option.value = path;
    option.textContent = path;
    dom.trackSourceSelect.appendChild(option);
  }
  if (previousValue && [...dom.trackSourceSelect.options].some((option) => option.value === previousValue)) {
    dom.trackSourceSelect.value = previousValue;
    return;
  }
  if (draft) {
    dom.trackSourceSelect.value = "__editor_draft__";
    return;
  }
  if (state.tracks.length) {
    dom.trackSourceSelect.value = state.tracks[0];
  }
}

function populateNetProfiles() {
  const previousValue = dom.netProfileSelect.value;
  dom.netProfileSelect.innerHTML = "";
  for (const path of state.netProfiles) {
    const option = document.createElement("option");
    option.value = path;
    option.textContent = path;
    dom.netProfileSelect.appendChild(option);
  }
  if (previousValue && [...dom.netProfileSelect.options].some((option) => option.value === previousValue)) {
    dom.netProfileSelect.value = previousValue;
    return;
  }
  if (state.netProfiles.includes("examples/net_profile_low_latency.json")) {
    dom.netProfileSelect.value = "examples/net_profile_low_latency.json";
  }
}

async function startTraining() {
  try {
    const body = buildTrackSourceBody();
    body.net_profile_path = dom.netProfileSelect.value;
    body.checkpoint_dir = dom.checkpointDirInput.value.trim();
    body.options = {
      updates: Math.max(1, Math.round(Common.toNumber(dom.trainUpdatesInput.value, 2000))),
      replay_every_updates: Math.max(0, Math.round(Common.toNumber(dom.replayEveryUpdatesInput.value, 50))),
      resume_latest: Boolean(dom.resumeLatestCheckbox.checked),
    };
    state.trainStatus = await Common.apiJson("POST", "/api/train/start", body);
    applyStatus(await Common.apiGet("/api/status"));
    state.livePreview = null;
    dom.trainingMessage.textContent = "训练已启动。";
    renderAll();
    await refreshLogs(true);
  } catch (error) {
    dom.trainingMessage.textContent = `启动训练失败：${Common.formatError(error)}`;
  }
}

async function stopTraining() {
  try {
    state.trainStatus = await Common.apiJson("POST", "/api/train/stop", {});
    applyStatus(await Common.apiGet("/api/status"));
    dom.trainingMessage.textContent = "训练已停止。";
    renderAll();
    await refreshLogs(true);
  } catch (error) {
    dom.trainingMessage.textContent = `停止训练失败：${Common.formatError(error)}`;
  }
}

function buildTrackSourceBody() {
  const value = dom.trackSourceSelect.value;
  if (value === "__editor_draft__") {
    const draft = Common.loadDraftTrack();
    if (!draft || !draft.track) {
      throw new Error("编辑器草稿不可用。");
    }
    return { track: draft.track };
  }
  if (!value) {
    throw new Error("必须选择赛道来源。");
  }
  return { track_path: value };
}

function renderAll() {
  const activeView = buildActiveView();
  renderPatch(activeView);
  renderMap(activeView);
  renderTrainingSummary(activeView);
  renderReplaySummary();
}

function buildActiveView() {
  if (state.trainStatus && state.trainStatus.running && state.livePreview && state.livePreview.track) {
    return {
      mode: "live",
      label: "实时预览",
      track: state.livePreview.track,
      obs: state.livePreview.obs || null,
      info: state.livePreview.info || {},
      boat: extractBoatState(state.livePreview.info),
      reward: state.livePreview.reward,
      done: state.livePreview.done,
      actionMask: state.livePreview.action_mask ?? state.livePreview.action,
      actionIndex: state.livePreview.action_index,
      training: state.livePreview.training || {},
      timestamp: Number(state.livePreview.timestamp || 0),
    };
  }
  if (state.replay && Array.isArray(state.replay.frames) && state.replay.frames.length && state.replay.track) {
    const frame = state.replay.frames[state.replay.frames.length - 1];
    return {
      mode: "replay",
      label: "最近回放",
      track: state.replay.track,
      obs: frame.obs || null,
      info: frame.info || {},
      boat: extractBoatState(frame.info),
      reward: frame.reward,
      done: frame.done,
      actionMask: frame.action_mask ?? frame.action,
      actionIndex: frame.action_index,
      replay: state.replay,
      timestamp: Number(frame.timestamp || state.replay.timestamp || 0),
    };
  }
  return null;
}

function renderPatch(activeView) {
  if (!activeView || !activeView.obs || !activeView.obs.grid) {
    Common.clearPatchCanvas(state.patchCtx, dom.trainingPatchCanvas, "暂无训练预览");
    dom.patchInfo.textContent = "策略当前看到的局部网格";
    return;
  }
  Common.drawPatchCanvas(state.patchCtx, dom.trainingPatchCanvas, activeView.obs.grid, {
    accent: activeView.mode === "live" ? "#2d7f49" : "#d0612a",
    title: activeView.label,
    yawDeg: activeView.boat ? activeView.boat.yaw_deg : null,
  });
  dom.patchInfo.textContent =
    `${activeView.label} | 动作=${Common.actionMaskLabel(activeView.actionMask)} | 奖励=${Common.formatMaybeNumber(activeView.reward, 3)}`;
}

function renderMap(activeView) {
  if (!activeView || !activeView.track) {
    clearMapCanvas("暂无赛道预览");
    dom.mapInfo.textContent = "暂无赛道预览";
    return;
  }
  const boat = activeView.mode === "live"
    ? projectBoatState(activeView.boat, activeView.timestamp)
    : activeView.boat || null;
  drawTrackMap(activeView.track, boat, activeView.mode);
  const displayBoat = boat || {};
  dom.mapInfo.textContent =
    `${activeView.label} | 位置=(${Common.formatMaybeNumber(displayBoat.x, 2)}, ${Common.formatMaybeNumber(displayBoat.z, 2)}) | 朝向=${Common.formatMaybeNumber(displayBoat.yaw_deg, 2)}`;
}

function renderTrainingSummary(activeView) {
  if (!activeView) {
    dom.trainingSummary.textContent = state.trainStatus && state.trainStatus.running
      ? "训练已启动，等待第一帧预览..."
      : "当前没有训练预览。";
    return;
  }
  const info = activeView.info || {};
  const boat = activeView.boat || {};
  const lines = [`来源=${activeView.label}`];
  lines.push(`动作=${Common.actionMaskLabel(activeView.actionMask)}`);
  lines.push(`动作索引=${activeView.actionIndex ?? "-"}`);
  lines.push(`奖励=${Common.formatMaybeNumber(activeView.reward, 3)}`);
  lines.push(`结束=${Boolean(activeView.done)}`);
  lines.push(`进度=${Common.formatMaybeNumber(info.progress, 3)}`);
  if (info.progress_delta !== undefined) {
    lines.push(`前进距离=${Common.formatMaybeNumber(info.progress_delta, 3)}`);
  }
  lines.push(`队列=${info.queue_size ?? "-"}`);
  lines.push(`步进 Tick=${info.ticks ?? "-"}`);
  lines.push(`位置=(${Common.formatMaybeNumber(boat.x, 2)}, ${Common.formatMaybeNumber(boat.z, 2)})`);
  lines.push(`速度=(${Common.formatMaybeNumber(boat.vx, 3)}, ${Common.formatMaybeNumber(boat.vz, 3)})`);
  if (info.forward_speed !== undefined) {
    lines.push(`沿赛道速度=${Common.formatMaybeNumber(info.forward_speed, 3)}`);
  }
  if (info.center_distance !== undefined) {
    lines.push(`偏离中线=${Common.formatMaybeNumber(info.center_distance, 3)}`);
  }
  if (info.heading_error_deg !== undefined) {
    lines.push(`方向误差=${Common.formatMaybeNumber(info.heading_error_deg, 1)}°`);
  }
  if (info.speed_reward !== undefined || info.center_reward !== undefined) {
    lines.push(
      `奖励分量=速度 ${Common.formatMaybeNumber(info.speed_reward, 3)} / 中线 ${Common.formatMaybeNumber(info.center_reward, 3)}`
    );
  }
  if (info.reverse_penalty !== undefined || info.stop_penalty !== undefined || info.spin_penalty !== undefined) {
    lines.push(
      `惩罚分量=反向 ${Common.formatMaybeNumber(info.reverse_penalty, 3)} / 停止 ${Common.formatMaybeNumber(info.stop_penalty, 3)} / 转圈 ${Common.formatMaybeNumber(info.spin_penalty, 3)}`
    );
  }
  if (info.heading_penalty !== undefined || info.u_turn_penalty !== undefined || info.yaw_speed_penalty !== undefined) {
    lines.push(
      `转向惩罚=大角度 ${Common.formatMaybeNumber(info.heading_penalty, 3)} / 掉头 ${Common.formatMaybeNumber(info.u_turn_penalty, 3)} / 角速度 ${Common.formatMaybeNumber(info.yaw_speed_penalty, 3)}`
    );
  }
  lines.push(`朝向=${Common.formatMaybeNumber(boat.yaw_deg, 2)}`);
  if (activeView.mode === "live") {
    const training = activeView.training || {};
    lines.push(`更新=${training.update ?? "-"}`);
    lines.push(`全局步数=${training.global_step ?? "-"}`);
    lines.push(`回合收益=${Common.formatMaybeNumber(training.episode_return, 3)}`);
    lines.push(`每秒步数=${Common.formatMaybeNumber(training.steps_per_second, 1)}`);
    lines.push(`结束原因=${training.last_terminal_reason || info.terminal_reason || "运行中"}`);
  } else {
    const replay = activeView.replay || {};
    lines.push(`保存于更新=${replay.saved_at_update ?? "-"}`);
    lines.push(`回放帧数=${replay.frame_count ?? "-"}`);
    lines.push(`回放收益=${Common.formatMaybeNumber(replay.episode_return, 3)}`);
    lines.push(`结束原因=${replay.terminal_reason || info.terminal_reason || "未知"}`);
  }
  dom.trainingSummary.textContent = lines.join("\n");
}

function renderReplaySummary() {
  if (!state.replay || !Array.isArray(state.replay.frames) || !state.replay.frames.length) {
    dom.replaySummary.textContent = "还没有可用回放。";
    return;
  }
  const lines = [];
  lines.push(`保存于更新=${state.replay.saved_at_update ?? "-"}`);
  lines.push(`触发更新=${state.replay.trigger_update ?? "-"}`);
  lines.push(`总帧数=${state.replay.frame_count ?? state.replay.frames.length}`);
  lines.push(`回放收益=${Common.formatMaybeNumber(state.replay.episode_return, 3)}`);
  lines.push(`结束原因=${state.replay.terminal_reason || "未知"}`);
  dom.replaySummary.textContent = lines.join("\n");
}

function extractBoatState(info) {
  const boat = info && info.state ? info.state : {};
  return {
    x: Number(boat.x || 0),
    z: Number(boat.z || 0),
    vx: Number(boat.vx || 0),
    vz: Number(boat.vz || 0),
    yaw_deg: Common.normalizeYawDegrees(boat.yaw_deg || 0),
    yaw_velocity: Number(boat.yaw_velocity || 0),
  };
}

function drawTrackMap(track, boat, mode) {
  const ctx = state.mapCtx;
  const canvas = dom.trainingMapCanvas;
  const cache = ensureMapCache(track);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(cache.canvas, 0, 0);
  if (boat) {
    const centerX = cache.offsetX + boat.x * cache.scale;
    const centerY = cache.offsetY + boat.z * cache.scale;
    const radius = Math.max(5, cache.scale * 0.35);
    const yawRad = (Number(boat.yaw_deg || 0) * Math.PI) / 180.0;
    const headingX = -Math.sin(yawRad);
    const headingY = Math.cos(yawRad);
    ctx.beginPath();
    ctx.fillStyle = mode === "live" ? "#2d7f49" : "#d0612a";
    ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(centerX, centerY);
    ctx.lineTo(centerX + headingX * radius * 2.3, centerY + headingY * radius * 2.3);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

function clearMapCanvas(message) {
  state.mapCtx.clearRect(0, 0, dom.trainingMapCanvas.width, dom.trainingMapCanvas.height);
  state.mapCtx.fillStyle = "#f6f1e6";
  state.mapCtx.fillRect(0, 0, dom.trainingMapCanvas.width, dom.trainingMapCanvas.height);
  state.mapCtx.fillStyle = "#576271";
  state.mapCtx.font = "16px Consolas, monospace";
  state.mapCtx.fillText(message, 22, 30);
}

function normalizeTileSymbol(symbol) {
  if (symbol === "P") {
    return "I";
  }
  if (symbol === " ") {
    return ".";
  }
  return Object.prototype.hasOwnProperty.call(TILE_COLORS, symbol) ? symbol : ".";
}

function startRenderLoop() {
  if (state.renderHandle) {
    window.cancelAnimationFrame(state.renderHandle);
  }
  const tick = () => {
    renderMap(buildActiveView());
    state.renderHandle = window.requestAnimationFrame(tick);
  };
  state.renderHandle = window.requestAnimationFrame(tick);
}

function projectBoatState(boat, timestampSeconds) {
  if (!boat) {
    return null;
  }
  const timestamp = Number(timestampSeconds);
  if (!Number.isFinite(timestamp) || timestamp <= 0) {
    return boat;
  }
  const ageSeconds = Math.max(0, Math.min(0.2, Date.now() / 1000 - timestamp));
  const tickDelta = ageSeconds / 0.05;
  return {
    ...boat,
    x: Number(boat.x || 0) + Number(boat.vx || 0) * tickDelta,
    z: Number(boat.z || 0) + Number(boat.vz || 0) * tickDelta,
    yaw_deg: Common.normalizeYawDegrees(Number(boat.yaw_deg || 0) + Number(boat.yaw_velocity || 0) * tickDelta),
  };
}

function ensureMapCache(track) {
  if (state.mapCache && state.mapCache.track === track) {
    return state.mapCache;
  }
  const key = buildTrackCacheKey(track);
  if (state.mapCache && state.mapCache.key === key) {
    state.mapCache.track = track;
    return state.mapCache;
  }

  const canvas = document.createElement("canvas");
  canvas.width = dom.trainingMapCanvas.width;
  canvas.height = dom.trainingMapCanvas.height;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#f6f1e6";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const tileSize = Math.max(0.1, Number(track.tile_size || 1));
  const worldWidth = Math.max(1, Number(track.width || 1) * tileSize);
  const worldHeight = Math.max(1, Number(track.height || 1) * tileSize);
  const padding = 24;
  const scale = Math.max(0.5, Math.min((canvas.width - padding * 2) / worldWidth, (canvas.height - padding * 2) / worldHeight));
  const offsetX = (canvas.width - worldWidth * scale) * 0.5;
  const offsetY = (canvas.height - worldHeight * scale) * 0.5;

  const rows = Array.isArray(track.tiles) ? track.tiles : [];
  for (let z = 0; z < rows.length; z += 1) {
    const row = String(rows[z] || "");
    for (let x = 0; x < row.length; x += 1) {
      ctx.fillStyle = TILE_COLORS[normalizeTileSymbol(row[x])] || TILE_COLORS["."];
      ctx.fillRect(offsetX + x * tileSize * scale, offsetY + z * tileSize * scale, Math.max(1, tileSize * scale), Math.max(1, tileSize * scale));
    }
  }

  drawTrackGuides(ctx, track, { offsetX, offsetY, scale });
  state.mapCache = { key, track, canvas, offsetX, offsetY, scale };
  return state.mapCache;
}

function drawTrackGuides(ctx, track, view) {
  const checkpoints = Array.isArray(track.checkpoints) ? track.checkpoints : [];
  const goal = track.goal || null;
  const centerline = Array.isArray(track.centerline) ? track.centerline : [];
  if (centerline.length > 1) {
    ctx.beginPath();
    for (let index = 0; index < centerline.length; index += 1) {
      const point = centerline[index];
      const x = view.offsetX + Number(point[0] || 0) * view.scale;
      const y = view.offsetY + Number(point[1] || 0) * view.scale;
      if (index === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = "rgba(255, 255, 255, 0.38)";
    ctx.lineWidth = Math.max(2, view.scale * 0.18);
    ctx.stroke();
  }
  for (const checkpoint of checkpoints) {
    drawCircle(ctx, checkpoint, view, "rgba(208, 97, 42, 0.28)", "rgba(208, 97, 42, 0.9)");
  }
  if (goal) {
    drawCircle(ctx, goal, view, "rgba(45, 127, 73, 0.25)", "rgba(45, 127, 73, 0.9)");
  }
}

function drawCircle(ctx, target, view, fillStyle, strokeStyle) {
  const centerX = view.offsetX + Number(target.x || 0) * view.scale;
  const centerY = view.offsetY + Number(target.z || 0) * view.scale;
  const radius = Math.max(4, Number(target.radius || 0) * view.scale);
  ctx.beginPath();
  ctx.fillStyle = fillStyle;
  ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = 2;
  ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
  ctx.stroke();
}

function buildTrackCacheKey(track) {
  return JSON.stringify({
    width: track.width,
    height: track.height,
    tile_size: track.tile_size,
    tiles: track.tiles,
    centerline: track.centerline,
    checkpoints: track.checkpoints,
    goal: track.goal,
  });
}

init();
