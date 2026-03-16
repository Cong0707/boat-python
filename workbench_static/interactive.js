"use strict";

const Common = window.WorkbenchCommon;
const ACTION_BITS = { KeyW: 1, KeyS: 2, KeyA: 4, KeyD: 8 };

const dom = {
  simulatorStatus: document.getElementById("simulatorStatus"),
  trainingStatus: document.getElementById("trainingStatus"),
  interactiveStatus: document.getElementById("interactiveStatus"),
  trackSourceSelect: document.getElementById("trackSourceSelect"),
  refreshTracksButton: document.getElementById("refreshTracksButton"),
  netProfileSelect: document.getElementById("netProfileSelect"),
  interactiveFpsInput: document.getElementById("interactiveFpsInput"),
  interactiveTicksInput: document.getElementById("interactiveTicksInput"),
  startInteractiveButton: document.getElementById("startInteractiveButton"),
  resetInteractiveButton: document.getElementById("resetInteractiveButton"),
  stopInteractiveButton: document.getElementById("stopInteractiveButton"),
  interactiveMessage: document.getElementById("interactiveMessage"),
  interactiveSummary: document.getElementById("interactiveSummary"),
  interactivePatchCanvas: document.getElementById("interactivePatchCanvas"),
  patchInfo: document.getElementById("patchInfo"),
};

const state = {
  status: null,
  tracks: [],
  netProfiles: [],
  interactiveStatus: null,
  interactiveFrame: null,
  interactiveActive: false,
  trackPreview: null,
  keyMask: 0,
  poller: null,
  stateTimer: null,
  stateInFlight: false,
  controlInFlight: false,
  controlQueued: false,
  lastSentKeyMask: null,
  patchCtx: dom.interactivePatchCanvas.getContext("2d"),
};

function init() {
  bindEvents();
  Common.clearPatchCanvas(state.patchCtx, dom.interactivePatchCanvas, "交互预览未启动");
  void bootstrap();
}

function bindEvents() {
  dom.refreshTracksButton.addEventListener("click", () => void refreshSources(true));
  dom.startInteractiveButton.addEventListener("click", () => void startInteractive());
  dom.resetInteractiveButton.addEventListener("click", () => void resetInteractive());
  dom.stopInteractiveButton.addEventListener("click", () => void stopInteractive());
  dom.interactiveFpsInput.addEventListener("change", () => {
    if (state.interactiveActive) {
      scheduleStatePoll(true);
    }
  });
  dom.interactiveTicksInput.addEventListener("change", () => {
    if (state.interactiveActive) {
      void pushControlState(true);
    }
  });
  dom.trackSourceSelect.addEventListener("change", () => {
    void syncTrackPreview(false);
  });

  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", () => {
    state.keyMask = 0;
    void pushControlState(true);
  });
}

async function bootstrap() {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSources();
    populateNetProfiles();
    await syncTrackPreview(false);
    renderInteractiveSummary();
    if (state.interactiveActive) {
      scheduleStatePoll(true);
    }
  } catch (error) {
    dom.interactiveMessage.textContent = `初始化失败：${Common.formatError(error)}`;
  }
  startPolling();
}

function startPolling() {
  stopPolling();
  state.poller = window.setInterval(() => void pollStatus(), 1500);
}

function stopPolling() {
  if (state.poller) {
    window.clearInterval(state.poller);
    state.poller = null;
  }
}

async function refreshSources(showMessage) {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSources();
    populateNetProfiles();
    await syncTrackPreview(false);
    if (showMessage) {
      dom.interactiveMessage.textContent = "赛道与配置列表已刷新。";
    }
  } catch (error) {
    if (showMessage) {
      dom.interactiveMessage.textContent = `刷新失败：${Common.formatError(error)}`;
    }
  }
}

async function pollStatus() {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSources();
    populateNetProfiles();
    if (!state.interactiveActive) {
      await syncTrackPreview(false);
    }
    renderInteractiveSummary();
    if (state.interactiveActive && !state.stateTimer && !state.stateInFlight) {
      scheduleStatePoll(false);
    }
  } catch (error) {
    console.error(error);
  }
}

function applyStatus(status) {
  state.status = status;
  state.tracks = status.tracks || [];
  state.netProfiles = status.net_profiles || [];
  state.interactiveStatus = status.interactive || null;
  state.interactiveActive = Boolean(state.interactiveStatus && state.interactiveStatus.active);
  if (state.interactiveStatus && state.interactiveStatus.track) {
    state.trackPreview = state.interactiveStatus.track;
  }
  state.interactiveFrame = state.interactiveStatus && state.interactiveStatus.frame ? state.interactiveStatus.frame : state.interactiveFrame;
  if (!state.interactiveActive && (!state.interactiveStatus || !state.interactiveStatus.frame)) {
    state.interactiveFrame = null;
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

async function startInteractive() {
  try {
    const body = buildTrackSourceBody();
    body.net_profile_path = dom.netProfileSelect.value;
    body.env_index = 0;
    body.ticks = Math.max(1, Math.round(Common.toNumber(dom.interactiveTicksInput.value, 1)));
    state.interactiveStatus = await Common.apiJson("POST", "/api/interactive/start", body);
    state.interactiveFrame = state.interactiveStatus.frame || null;
    state.interactiveActive = Boolean(state.interactiveStatus.active);
    if (state.interactiveStatus.track) {
      state.trackPreview = state.interactiveStatus.track;
    }
    applyStatus(await Common.apiGet("/api/status"));
    state.keyMask = 0;
    state.lastSentKeyMask = null;
    dom.interactiveMessage.textContent = "交互会话已启动。";
    renderInteractiveSummary();
    scheduleStatePoll(true);
  } catch (error) {
    dom.interactiveMessage.textContent = `启动交互失败：${Common.formatError(error)}`;
  }
}

async function resetInteractive() {
  if (!state.interactiveActive) {
    return;
  }
  try {
    state.keyMask = 0;
    state.lastSentKeyMask = null;
    state.interactiveStatus = await Common.apiJson("POST", "/api/interactive/reset", {});
    state.interactiveFrame = state.interactiveStatus.frame || null;
    if (state.interactiveStatus.track) {
      state.trackPreview = state.interactiveStatus.track;
    }
    applyStatus(await Common.apiGet("/api/status"));
    dom.interactiveMessage.textContent = "交互会话已重置。";
    renderInteractiveSummary();
  } catch (error) {
    dom.interactiveMessage.textContent = `重置失败：${Common.formatError(error)}`;
  }
}

async function stopInteractive() {
  window.clearTimeout(state.stateTimer);
  state.stateTimer = null;
  state.keyMask = 0;
  state.lastSentKeyMask = null;
  state.controlQueued = false;
  try {
    state.interactiveStatus = await Common.apiJson("POST", "/api/interactive/stop", {});
    applyStatus(await Common.apiGet("/api/status"));
    dom.interactiveMessage.textContent = "交互会话已停止。";
  } catch (error) {
    dom.interactiveMessage.textContent = `停止失败：${Common.formatError(error)}`;
  }
  state.interactiveActive = false;
  state.interactiveFrame = null;
  renderInteractiveSummary();
}

async function syncTrackPreview(showMessage) {
  try {
    const value = dom.trackSourceSelect.value;
    if (value === "__editor_draft__") {
      const draft = Common.loadDraftTrack();
      state.trackPreview = draft && draft.track ? draft.track : null;
    } else if (value) {
      const payload = await Common.apiGet(`/api/tracks?path=${encodeURIComponent(value)}`);
      state.trackPreview = payload.track || null;
    } else {
      state.trackPreview = null;
    }
    if (!state.interactiveActive) {
      renderInteractiveSummary();
    }
  } catch (error) {
    if (showMessage) {
      dom.interactiveMessage.textContent = `读取赛道失败：${Common.formatError(error)}`;
    }
  }
}

function scheduleStatePoll(immediate) {
  window.clearTimeout(state.stateTimer);
  if (!state.interactiveActive) {
    return;
  }
  const fps = Math.max(5, Math.round(Common.toNumber(dom.interactiveFpsInput.value, 30)));
  const delay = immediate ? 0 : Math.max(0, Math.round(1000 / fps));
  state.stateTimer = window.setTimeout(() => void pollInteractiveState(), delay);
}

async function pollInteractiveState() {
  if (!state.interactiveActive || state.stateInFlight) {
    return;
  }
  state.stateInFlight = true;
  try {
    state.interactiveStatus = await Common.apiGet("/api/interactive/state");
    state.interactiveActive = Boolean(state.interactiveStatus && state.interactiveStatus.active);
    state.interactiveFrame = state.interactiveStatus.frame || null;
    if (state.interactiveStatus && state.interactiveStatus.track) {
      state.trackPreview = state.interactiveStatus.track;
    }
    renderInteractiveSummary();
  } catch (error) {
    dom.interactiveMessage.textContent = `读取实时状态失败：${Common.formatError(error)}`;
    state.interactiveActive = false;
  } finally {
    state.stateInFlight = false;
  }
  if (state.interactiveActive) {
    scheduleStatePoll(false);
  }
}

async function pushControlState(force) {
  if (!state.interactiveActive) {
    return;
  }
  const nextAction = state.keyMask & 0x0F;
  if (!force && state.lastSentKeyMask === nextAction && !state.controlInFlight) {
    return;
  }
  if (state.controlInFlight) {
    state.controlQueued = true;
    return;
  }
  state.controlInFlight = true;
  try {
    const ticks = Math.max(1, Math.round(Common.toNumber(dom.interactiveTicksInput.value, 1)));
    state.interactiveStatus = await Common.apiJson("POST", "/api/interactive/control", {
      action: nextAction,
      ticks,
    });
    state.interactiveActive = Boolean(state.interactiveStatus && state.interactiveStatus.active);
    state.interactiveFrame = state.interactiveStatus.frame || null;
    if (state.interactiveStatus && state.interactiveStatus.track) {
      state.trackPreview = state.interactiveStatus.track;
    }
    state.lastSentKeyMask = nextAction;
    renderInteractiveSummary();
  } catch (error) {
    dom.interactiveMessage.textContent = `更新控制失败：${Common.formatError(error)}`;
    state.interactiveActive = false;
  } finally {
    state.controlInFlight = false;
  }
  if (state.controlQueued) {
    state.controlQueued = false;
    if (state.interactiveActive && state.lastSentKeyMask !== (state.keyMask & 0x0F)) {
      void pushControlState(true);
    }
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

function renderInteractiveSummary() {
  const activeView = buildActiveView();
  if (!activeView) {
    dom.interactiveSummary.textContent = state.interactiveActive ? "交互会话已启动，等待状态..." : "交互会话未启动。";
    if (!state.interactiveActive) {
      Common.clearPatchCanvas(state.patchCtx, dom.interactivePatchCanvas, "交互预览未启动");
      dom.patchInfo.textContent = "策略当前的局部采样窗口";
    }
    return;
  }
  renderInteractivePatch(activeView);
  const info = activeView.info || {};
  const boat = activeView.boat || {};
  const lines = [
    `输入动作=${Common.actionMaskLabel(state.keyMask)}`,
    `服务端动作=${Common.actionMaskLabel(activeView.actionMask)}`,
    `奖励=${Common.formatMaybeNumber(activeView.reward, 3)}`,
    `结束=${Boolean(activeView.done)}`,
    `结束原因=${info.terminal_reason || "运行中"}`,
    `步进 Tick=${info.ticks ?? "-"}`,
    `每次推进 Tick=${state.interactiveStatus && state.interactiveStatus.ticks_per_update ? state.interactiveStatus.ticks_per_update : 1}`,
    `实时步进间隔=${Common.formatMaybeNumber(state.interactiveStatus && state.interactiveStatus.loop_interval_ms, 1)} ms`,
    `进度=${Common.formatMaybeNumber(info.progress, 3)}`,
    `队列=${info.queue_size ?? "-"}`,
    `位置=(${Common.formatMaybeNumber(boat.x, 2)}, ${Common.formatMaybeNumber(boat.z, 2)})`,
    `速度=(${Common.formatMaybeNumber(boat.vx, 3)}, ${Common.formatMaybeNumber(boat.vz, 3)})`,
    `朝向=${Common.formatMaybeNumber(boat.yaw_deg, 2)}`,
  ];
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
    lines.push("观测常量警告=当前帧不是 50 / 51 / -1，通常说明你连到的是旧模拟器进程");
  }
  dom.interactiveSummary.textContent = lines.join("\n");
}

function buildActiveView() {
  const frame = state.interactiveFrame;
  const track = state.interactiveStatus && state.interactiveStatus.track ? state.interactiveStatus.track : state.trackPreview;
  if (!frame || !track) {
    return null;
  }
  return {
    mode: "interactive",
    label: "交互预览",
    track,
    obs: frame.obs || null,
    info: frame.info || {},
    boat: extractBoatState(frame.info),
    reward: frame.reward,
    done: frame.done,
    actionMask: frame.action_mask ?? frame.action ?? state.keyMask,
    actionIndex: frame.action_index,
    timestamp: Number(frame.timestamp || 0),
  };
}

function renderInteractivePatch(activeView) {
  if (!activeView || !activeView.obs || (!activeView.obs.grid && !activeView.obs.grid_size)) {
    Common.clearPatchCanvas(state.patchCtx, dom.interactivePatchCanvas, "交互预览未启动");
    dom.patchInfo.textContent = "策略当前的局部采样窗口";
    return;
  }
  const patchBoat = activeView.boat || null;
  Common.drawPatchCanvas(state.patchCtx, dom.interactivePatchCanvas, activeView.obs.grid, {
    accent: "#d0612a",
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

function shouldCaptureGameKey(event) {
  const target = event.target;
  return !(
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  );
}

function onKeyDown(event) {
  if (!shouldCaptureGameKey(event) || !state.interactiveActive) {
    return;
  }
  if (event.code in ACTION_BITS) {
    state.keyMask |= ACTION_BITS[event.code];
    event.preventDefault();
    void pushControlState(false);
  }
  if (event.code === "KeyR") {
    event.preventDefault();
    void resetInteractive();
  }
}

function onKeyUp(event) {
  if (!state.interactiveActive) {
    return;
  }
  if (event.code in ACTION_BITS) {
    state.keyMask &= ~ACTION_BITS[event.code];
    event.preventDefault();
    void pushControlState(false);
  }
}

init();
