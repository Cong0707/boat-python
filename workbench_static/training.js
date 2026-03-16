"use strict";

const Common = window.WorkbenchCommon;
const UI_BUILD = document.body.dataset.staticVersion || "dev";

const TILE_COLORS = {
  ".": "#ece4d4",
  "#": "#403730",
  "I": "#d8f6ff",
  "B": "#4d9dff",
  "~": "#2c7f93",
};

const POPULATION_COLORS = [
  "#d04f3d",
  "#267d64",
  "#2f6fb1",
  "#b26a1f",
  "#8f4bb8",
  "#0c7f8c",
  "#c23f70",
  "#5a7c1e",
  "#7d4f2d",
  "#4962b2",
];

const dom = {
  simulatorStatus: document.getElementById("simulatorStatus"),
  trainingStatus: document.getElementById("trainingStatus"),
  interactiveStatus: document.getElementById("interactiveStatus"),
  trackSourceSelect: document.getElementById("trackSourceSelect"),
  refreshTracksButton: document.getElementById("refreshTracksButton"),
  netProfileSelect: document.getElementById("netProfileSelect"),
  trainUpdatesInput: document.getElementById("trainUpdatesInput"),
  hiddenSizeInput: document.getElementById("hiddenSizeInput"),
  encoderDimInput: document.getElementById("encoderDimInput"),
  checkpointDirInput: document.getElementById("checkpointDirInput"),
  replayEveryUpdatesInput: document.getElementById("replayEveryUpdatesInput"),
  resumeLatestCheckbox: document.getElementById("resumeLatestCheckbox"),
  startTrainingButton: document.getElementById("startTrainingButton"),
  stopTrainingButton: document.getElementById("stopTrainingButton"),
  trainingMessage: document.getElementById("trainingMessage"),
  trainingMapCanvas: document.getElementById("trainingMapCanvas"),
  mapInfo: document.getElementById("mapInfo"),
  cohortSummary: document.getElementById("cohortSummary"),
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
  simulatorPreview: null,
  replay: null,
  mapCache: null,
  pollers: {
    status: null,
    preview: null,
    simulatorPreview: null,
    replay: null,
    logs: null,
  },
  inFlight: {
    status: false,
    preview: false,
    simulatorPreview: false,
    replay: false,
    logs: false,
  },
  patchCtx: dom.trainingPatchCanvas.getContext("2d"),
  mapCtx: dom.trainingMapCanvas.getContext("2d"),
  renderHandle: null,
  trainFormSignature: "",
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
    await Promise.all([pollLivePreview(true), pollSimulatorPreview(), pollReplay(), refreshLogs(false)]);
  } catch (error) {
    dom.trainingMessage.textContent = `初始化失败：${Common.formatError(error)}`;
  }
  renderAll();
  startPollers();
}

function startPollers() {
  stopPollers();
  state.pollers.status = window.setInterval(() => void pollStatus(), 1000);
  state.pollers.preview = window.setInterval(() => void pollLivePreview(), 33);
  state.pollers.simulatorPreview = window.setInterval(() => void pollSimulatorPreview(), 33);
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

async function pollSimulatorPreview() {
  if (state.inFlight.simulatorPreview) {
    return;
  }
  state.inFlight.simulatorPreview = true;
  try {
    const payload = await Common.apiGet("/api/simulator-preview");
    state.simulatorPreview = payload.preview || null;
    renderAll();
  } catch (error) {
    console.error(error);
  } finally {
    state.inFlight.simulatorPreview = false;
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
  syncTrainFormFromStatus();
  Common.updateStatusPills(status, {
    simulator: dom.simulatorStatus,
    training: dom.trainingStatus,
    interactive: dom.interactiveStatus,
  });
}

function syncTrainFormFromStatus() {
  if (!state.trainStatus) {
    return;
  }
  const checkpointDir = state.trainStatus.checkpoint_dir || "";
  const lastArgs = state.trainStatus.last_args || {};
  const lastOptions = lastArgs.options || {};
  const signature = JSON.stringify({
    checkpoint_dir: checkpointDir,
    track_path: lastArgs.track_path || "",
    net_profile_path: lastArgs.net_profile_path || "",
    updates: lastOptions.updates,
    hidden_size: lastOptions.hidden_size,
    encoder_dim: lastOptions.encoder_dim,
    replay_every_updates: lastOptions.replay_every_updates,
  });
  if (signature === state.trainFormSignature) {
    return;
  }
  state.trainFormSignature = signature;
  if (checkpointDir) {
    dom.checkpointDirInput.value = checkpointDir;
  }
  if (lastArgs.track_path && [...dom.trackSourceSelect.options].some((option) => option.value === lastArgs.track_path)) {
    dom.trackSourceSelect.value = lastArgs.track_path;
  }
  if (lastArgs.net_profile_path && [...dom.netProfileSelect.options].some((option) => option.value === lastArgs.net_profile_path)) {
    dom.netProfileSelect.value = lastArgs.net_profile_path;
  }
  if (lastOptions.updates !== undefined) {
    dom.trainUpdatesInput.value = Math.max(1, Number(lastOptions.updates) || 2000);
  }
  if (lastOptions.replay_every_updates !== undefined) {
    dom.replayEveryUpdatesInput.value = Math.max(0, Number(lastOptions.replay_every_updates) || 0);
  }
  if (lastOptions.hidden_size !== undefined) {
    dom.hiddenSizeInput.value = Math.max(64, Number(lastOptions.hidden_size) || 192);
  }
  if (lastOptions.encoder_dim !== undefined) {
    dom.encoderDimInput.value = Math.max(32, Number(lastOptions.encoder_dim) || 96);
  }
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
    const hiddenSize = Math.max(64, Math.round(Common.toNumber(dom.hiddenSizeInput.value, 160)));
    const encoderDim = Math.max(32, Math.round(Common.toNumber(dom.encoderDimInput.value, 80)));
    const body = buildTrackSourceBody();
    body.net_profile_path = dom.netProfileSelect.value;
    body.checkpoint_dir = dom.checkpointDirInput.value.trim();
    body.options = {
      updates: Math.max(1, Math.round(Common.toNumber(dom.trainUpdatesInput.value, 2000))),
      hidden_size: hiddenSize,
      encoder_dim: encoderDim,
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
  const mapView = buildMapView(activeView);
  renderPatch(activeView);
  renderMap(mapView);
  renderCohortSummary(activeView);
  renderTrainingSummary(activeView);
  renderReplaySummary();
}

function buildActiveView() {
  if (state.trainStatus && state.trainStatus.running) {
    if (!state.livePreview || !state.livePreview.track) {
      return null;
    }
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
      population: Array.isArray(state.livePreview.population) ? state.livePreview.population : [],
      mapPopulation: Array.isArray(state.livePreview.map_population)
        ? state.livePreview.map_population
        : (Array.isArray(state.livePreview.population) ? state.livePreview.population : []),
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

function buildMapView(activeView) {
  if (state.simulatorPreview && state.simulatorPreview.track) {
    return {
      mode: "simulator",
      label: "模拟器实时地图",
      track: state.simulatorPreview.track,
      population: Array.isArray(state.simulatorPreview.population) ? state.simulatorPreview.population : [],
      timestamp: Number(state.simulatorPreview.timestamp || 0),
      realtimeRunning: Boolean(state.simulatorPreview.realtime_running),
      realtimeIntervalMs: Number(state.simulatorPreview.realtime_interval_ms || 0),
      batchSize: Number(state.simulatorPreview.batch_size || 0),
    };
  }
  return activeView;
}

function renderPatch(activeView) {
  if (!activeView || !activeView.obs || (!activeView.obs.grid && !activeView.obs.grid_size)) {
    Common.clearPatchCanvas(state.patchCtx, dom.trainingPatchCanvas, "暂无训练预览");
    dom.patchInfo.textContent = "策略当前的局部采样窗口";
    return;
  }
  const patchBoat = activeView.mode === "live"
    ? projectBoatState(activeView.boat, activeView.timestamp)
    : activeView.boat || null;
  Common.drawPatchCanvas(state.patchCtx, dom.trainingPatchCanvas, activeView.obs.grid, {
    accent: activeView.mode === "live" ? "#2d7f49" : "#d0612a",
    title: activeView.label,
    yawDeg: patchBoat ? patchBoat.yaw_deg : null,
    boat: patchBoat,
    track: activeView.track,
    gridSize: Number(activeView.obs && activeView.obs.grid_size) || null,
    gridHeight: Number(activeView.obs && activeView.obs.grid_height) || null,
    gridWidth: Number(activeView.obs && activeView.obs.grid_width) || null,
    observationLayout: activeView.info && activeView.info.observation_layout,
    scanMaxDistance: Number(activeView.info && activeView.info.scan_max_distance_tiles) || 50,
    forwardMarkerValue: Number(activeView.info && activeView.info.scan_forward_marker_value),
    rearMarkerValue: Number(activeView.info && activeView.info.scan_rear_marker_value),
  });
  const layout = activeView.info && typeof activeView.info.observation_layout === "string" && activeView.info.observation_layout.startsWith("scan_")
    ? "低维距离环扫描"
    : activeView.info && activeView.info.observation_layout === "32x32_radar360"
      ? "32x32 360°雷达路况"
      : "局部路线观测";
  dom.patchInfo.textContent =
    `${activeView.label} | ${layout} | 动作=${Common.actionMaskLabel(activeView.actionMask)} | 奖励=${Common.formatMaybeNumber(activeView.reward, 3)}`;
}

function renderMap(activeView) {
  if (!activeView || !activeView.track) {
    clearMapCanvas("暂无赛道预览");
    dom.mapInfo.textContent = `暂无赛道预览 | 前端=${UI_BUILD}`;
    return;
  }
  const boat = activeView.mode === "live"
    ? projectBoatState(activeView.boat, activeView.timestamp)
    : activeView.boat || null;
  const mapPopulationSource = activeView.mode === "live"
    ? (Array.isArray(activeView.mapPopulation) ? activeView.mapPopulation : [])
    : activeView.mode === "simulator"
      ? (Array.isArray(activeView.population) ? activeView.population : [])
    : [];
  const population = activeView.mode === "live" || activeView.mode === "simulator"
    ? projectPopulationBoats(mapPopulationSource, activeView.timestamp)
    : [];
  drawTrackMap(activeView.track, boat, activeView.mode, population);
  const waitingCount = population.filter((item) => item.done).length;
  if (population.length) {
    const activeCount = population.length - waitingCount;
    const batchLabel = activeView.mode === "simulator" && activeView.batchSize
      ? ` | 批量=${activeView.batchSize}`
      : "";
    const realtimeLabel = activeView.mode === "simulator" && activeView.realtimeIntervalMs
      ? ` | Java=${activeView.realtimeRunning ? "实时运行" : "静止"} ${Common.formatMaybeNumber(activeView.realtimeIntervalMs, 0)}ms`
      : "";
    dom.mapInfo.textContent =
      `${activeView.label} | 可见环境=${population.length} | 运行中=${activeCount}${waitingCount ? ` | 等待重开=${waitingCount}` : ""}${batchLabel}${realtimeLabel} | 前端=${UI_BUILD}`;
    return;
  }
  const displayBoat = boat || {};
  dom.mapInfo.textContent =
    `${activeView.label} | 位置=(${Common.formatMaybeNumber(displayBoat.x, 2)}, ${Common.formatMaybeNumber(displayBoat.z, 2)}) | 朝向=${Common.formatMaybeNumber(displayBoat.yaw_deg, 2)} | 前端=${UI_BUILD}`;
}

function renderCohortSummary(activeView) {
  if (!dom.cohortSummary) {
    return;
  }
  const lines = [`前端版本=${UI_BUILD}`];
  const simulatorPreview = state.simulatorPreview || null;
  if (simulatorPreview && Array.isArray(simulatorPreview.population)) {
    const population = simulatorPreview.population;
    const waitingCount = population.filter((item) => item && item.done).length;
    lines.push(`批环境快照=${population.length}/${simulatorPreview.batch_size || population.length || "-"}`);
    lines.push(`等待重开=${waitingCount}`);
    lines.push(`Java实时=${simulatorPreview.realtime_running ? "运行中" : "静止"}`);
    if (simulatorPreview.realtime_interval_ms !== undefined) {
      lines.push(`推送间隔=${Common.formatMaybeNumber(simulatorPreview.realtime_interval_ms, 0)}ms`);
    }
    dom.cohortSummary.textContent = lines.join("\n");
    return;
  }
  if (!activeView || activeView.mode !== "live") {
    lines.push("批环境快照=暂无实时训练");
    dom.cohortSummary.textContent = lines.join("\n");
    return;
  }
  lines.push("批环境快照=等待模拟器地图流");
  lines.push(`预览时间=${formatPreviewTimestamp(activeView.timestamp)}`);
  dom.cohortSummary.textContent = lines.join("\n");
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
  const population = Array.isArray(activeView.population) ? activeView.population : [];
  const lines = [`前端版本=${UI_BUILD}`, `来源=${activeView.label}`];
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
  if (info.spin_ticks !== undefined) {
    lines.push(`连续空转 Tick=${info.spin_ticks}`);
  }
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
  if (info.speed_reward !== undefined || info.center_reward !== undefined || info.drift_reward !== undefined) {
    lines.push(
      `奖励分量=速度 ${Common.formatMaybeNumber(info.speed_reward, 3)} / 中线 ${Common.formatMaybeNumber(info.center_reward, 3)} / 漂移 ${Common.formatMaybeNumber(info.drift_reward, 3)}`
    );
  }
  if (info.reverse_penalty !== undefined || info.stop_penalty !== undefined || info.spin_penalty !== undefined) {
    lines.push(
      `惩罚分量=反向 ${Common.formatMaybeNumber(info.reverse_penalty, 3)} / 停止 ${Common.formatMaybeNumber(info.stop_penalty, 3)} / 转圈 ${Common.formatMaybeNumber(info.spin_penalty, 3)}`
    );
  }
  if (info.heading_penalty !== undefined || info.u_turn_penalty !== undefined || info.yaw_speed_penalty !== undefined || info.heading_bonus !== undefined) {
    lines.push(
      `朝向项=奖励 ${Common.formatMaybeNumber(info.heading_bonus, 3)} / 惩罚 ${Common.formatMaybeNumber(info.heading_penalty, 3)} / 掉头 ${Common.formatMaybeNumber(info.u_turn_penalty, 3)} / 角速度 ${Common.formatMaybeNumber(info.yaw_speed_penalty, 3)}`
    );
  }
  if (info.straight_turn_penalty !== undefined) {
    lines.push(`直道转向惩罚=${Common.formatMaybeNumber(info.straight_turn_penalty, 3)} | 赛道转角=${Common.formatMaybeNumber(info.track_turn_angle_deg, 1)}°`);
  }
  if (info.scan_bins !== undefined || info.scan_max_distance_tiles !== undefined) {
    lines.push(
      `扫描观测=${info.scan_bins ?? "-"} bins / 最大墙距 ${Common.formatMaybeNumber(info.scan_max_distance_tiles, 1)} / 前标 ${Common.formatMaybeNumber(info.scan_forward_marker_value, 0)} / 后标 ${Common.formatMaybeNumber(info.scan_rear_marker_value, 0)}`
    );
  }
  if (info.spin_loop_straight_limit !== undefined || info.spin_loop_curve_limit !== undefined) {
    lines.push(
      `转圈失败阈值=直道 ${info.spin_loop_straight_limit ?? "-"} / 弯道 ${info.spin_loop_curve_limit ?? "-"} / 当前上限 ${info.spin_loop_limit ?? "-"}`
    );
  }
  if (
    info.scan_max_distance_tiles !== undefined
    && (
      Number(info.scan_max_distance_tiles) !== 50
      || Number(info.scan_forward_marker_value) !== 51
      || Number(info.scan_rear_marker_value) !== -1
    )
  ) {
    lines.push("观测常量警告=当前帧不是 50 / 51 / -1，通常说明你看到的是旧模拟器或旧回放");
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

function extractPopulationBoat(entry) {
  const boat = extractBoatState(entry && entry.info ? entry.info : {});
  return {
    ...boat,
    env_index: Number(entry && entry.env_index !== undefined ? entry.env_index : -1),
    model_index: Number(entry && entry.model_index !== undefined ? entry.model_index : -1),
    action_mask: Number(entry && entry.action_mask !== undefined ? entry.action_mask : 0),
    done: Boolean(entry && entry.done),
  };
}

function projectPopulationBoats(population, timestampSeconds) {
  if (!Array.isArray(population)) {
    return [];
  }
  return population
    .map((entry) => {
      const projected = projectBoatState(extractPopulationBoat(entry), timestampSeconds);
      if (!projected) {
        return null;
      }
      return {
        ...projected,
        env_index: Number(entry.env_index ?? -1),
        model_index: Number(entry.model_index ?? -1),
        action_mask: Number(entry.action_mask ?? 0),
        done: Boolean(entry.done),
      };
    })
    .filter(Boolean);
}

function drawTrackMap(track, boat, mode, population = []) {
  const ctx = state.mapCtx;
  const canvas = dom.trainingMapCanvas;
  const cache = ensureMapCache(track);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(cache.canvas, 0, 0);
  if (Array.isArray(population) && population.length) {
    for (const item of population) {
      const baseColor = POPULATION_COLORS[((item.model_index % POPULATION_COLORS.length) + POPULATION_COLORS.length) % POPULATION_COLORS.length];
      const markerIndex = Number.isFinite(Number(item.env_index)) && Number(item.env_index) >= 0
        ? Number(item.env_index) + 1
        : Number(item.model_index) + 1;
      drawBoatMarker(ctx, cache, item, item.done ? `${baseColor}66` : baseColor, `E${markerIndex}`, item.done);
    }
    return;
  }
  if (boat) {
    drawBoatMarker(ctx, cache, boat, mode === "live" ? "#2d7f49" : "#d0612a", "", false);
  }
}

function drawBoatMarker(ctx, cache, boat, color, label, waitingReset) {
  const centerX = Number.isFinite(boat.draw_x) ? boat.draw_x : cache.offsetX + boat.x * cache.scale;
  const centerY = Number.isFinite(boat.draw_y) ? boat.draw_y : cache.offsetY + boat.z * cache.scale;
  const radius = Math.max(5, cache.scale * 0.35);
  const yawRad = (Number(boat.yaw_deg || 0) * Math.PI) / 180.0;
  const headingX = -Math.sin(yawRad);
  const headingY = Math.cos(yawRad);
  ctx.beginPath();
  ctx.fillStyle = color;
  ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
  ctx.fill();
  if (waitingReset) {
    ctx.beginPath();
    ctx.arc(centerX, centerY, radius + 2.5, 0, Math.PI * 2);
    ctx.strokeStyle = "#1f2430";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(centerX, centerY);
  ctx.lineTo(centerX + headingX * radius * 2.3, centerY + headingY * radius * 2.3);
  ctx.strokeStyle = waitingReset ? "#1f2430" : "#ffffff";
  ctx.lineWidth = 2;
  ctx.stroke();
  if (label) {
    ctx.fillStyle = "#1f2430";
    ctx.font = "12px Consolas, monospace";
    ctx.fillText(label, centerX + radius + 3, centerY - radius - 1);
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

function formatPreviewTimestamp(timestampSeconds) {
  const timestamp = Number(timestampSeconds || 0);
  if (!Number.isFinite(timestamp) || timestamp <= 0) {
    return "-";
  }
  return new Date(timestamp * 1000).toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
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
