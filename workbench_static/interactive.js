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
  stepTimer: null,
  stepping: false,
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
  dom.trackSourceSelect.addEventListener("change", () => {
    void syncTrackPreview(false);
  });

  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", () => {
    state.keyMask = 0;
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
      scheduleStep(true);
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
    if (state.interactiveActive && !state.stepTimer && !state.stepping) {
      scheduleStep(false);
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
    state.interactiveStatus = await Common.apiJson("POST", "/api/interactive/start", body);
    state.interactiveFrame = state.interactiveStatus.frame || null;
    state.interactiveActive = Boolean(state.interactiveStatus.active);
    if (state.interactiveStatus.track) {
      state.trackPreview = state.interactiveStatus.track;
    }
    applyStatus(await Common.apiGet("/api/status"));
    state.keyMask = 0;
    dom.interactiveMessage.textContent = "交互会话已启动。";
    renderInteractiveSummary();
    scheduleStep(true);
  } catch (error) {
    dom.interactiveMessage.textContent = `启动交互失败：${Common.formatError(error)}`;
  }
}

async function resetInteractive() {
  if (!state.interactiveActive) {
    return;
  }
  try {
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
  window.clearTimeout(state.stepTimer);
  state.stepTimer = null;
  state.keyMask = 0;
  state.stepping = false;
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

function scheduleStep(immediate) {
  window.clearTimeout(state.stepTimer);
  if (!state.interactiveActive) {
    return;
  }
  const fps = Math.max(5, Math.round(Common.toNumber(dom.interactiveFpsInput.value, 30)));
  const delay = immediate ? 0 : Math.max(0, Math.round(1000 / fps));
  state.stepTimer = window.setTimeout(() => void stepInteractive(), delay);
}

async function stepInteractive() {
  if (!state.interactiveActive || state.stepping) {
    return;
  }
  state.stepping = true;
  try {
    const ticks = Math.max(1, Math.round(Common.toNumber(dom.interactiveTicksInput.value, 1)));
    state.interactiveStatus = await Common.apiJson("POST", "/api/interactive/step", {
      action: state.keyMask,
      ticks,
    });
    state.interactiveFrame = state.interactiveStatus.frame || null;
    renderInteractiveSummary();
  } catch (error) {
    dom.interactiveMessage.textContent = `步进失败：${Common.formatError(error)}`;
    state.interactiveActive = false;
  } finally {
    state.stepping = false;
  }
  if (state.interactiveActive) {
    scheduleStep(false);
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
    `奖励=${Common.formatMaybeNumber(activeView.reward, 3)}`,
    `结束=${Boolean(activeView.done)}`,
    `结束原因=${info.terminal_reason || "运行中"}`,
    `步进 Tick=${info.ticks ?? "-"}`,
    `进度=${Common.formatMaybeNumber(info.progress, 3)}`,
    `队列=${info.queue_size ?? "-"}`,
    `位置=(${Common.formatMaybeNumber(boat.x, 2)}, ${Common.formatMaybeNumber(boat.z, 2)})`,
    `速度=(${Common.formatMaybeNumber(boat.vx, 3)}, ${Common.formatMaybeNumber(boat.vz, 3)})`,
    `朝向=${Common.formatMaybeNumber(boat.yaw_deg, 2)}`,
  ];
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
  if (!activeView || !activeView.obs || !activeView.obs.grid) {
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
    cellWorldSize: Number(activeView.info && activeView.info.observation_cell_world_size) || null,
  });
  dom.patchInfo.textContent =
    `${activeView.label} | 8x8区块路线观测 | 动作=${Common.actionMaskLabel(activeView.actionMask)} | 奖励=${Common.formatMaybeNumber(activeView.reward, 3)}`;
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
  }
}

init();
