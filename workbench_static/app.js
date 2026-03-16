"use strict";

const Common = window.WorkbenchCommon;

const TILE_TYPES = [
  { symbol: ".", label: "空气", color: "#ece4d4", border: "#c7bea8" },
  { symbol: "#", label: "墙体", color: "#403730", border: "#2b241f" },
  { symbol: "I", label: "冰面", color: "#d8f6ff", border: "#9fd4e8" },
  { symbol: "B", label: "蓝冰", color: "#4d9dff", border: "#2c62a4" },
  { symbol: "~", label: "水面", color: "#2c7f93", border: "#195664" },
];

const TILE_LOOKUP = Object.fromEntries(TILE_TYPES.map((tile) => [tile.symbol, tile]));
const REWARD_FIELDS = [
  ["progress_scale", "进度奖励"],
  ["time_penalty", "时间惩罚"],
  ["speed_reward_scale", "速度奖励"],
  ["center_reward_scale", "中线奖励"],
  ["center_reward_radius", "中线半径"],
  ["wall_penalty", "撞墙惩罚"],
  ["reverse_penalty_scale", "反向惩罚"],
  ["stop_penalty", "停止惩罚"],
  ["stop_speed_threshold", "停止阈值"],
  ["spin_penalty_scale", "转圈惩罚"],
  ["spin_speed_threshold", "转圈阈值"],
  ["spin_loop_straight_limit", "直道转圈上限"],
  ["spin_loop_curve_limit", "弯道转圈上限"],
  ["heading_penalty_scale", "方向惩罚"],
  ["heading_penalty_start_deg", "方向起罚角"],
  ["u_turn_penalty_scale", "掉头惩罚"],
  ["straight_turn_penalty_scale", "直道转向惩罚"],
  ["straight_turn_speed_threshold", "直道速度阈值"],
  ["straight_turn_angle_deg", "直道判定角"],
  ["conflict_action_penalty", "冲突惩罚"],
  ["yaw_speed_penalty", "偏航惩罚"],
  ["yaw_speed_limit", "偏航上限"],
  ["checkpoint_reward", "检查点奖励"],
  ["goal_reward", "终点奖励"],
  ["stagnation_penalty", "停滞惩罚"],
  ["max_stagnation_steps", "停滞上限"],
];

const DEFAULT_REWARD_CONFIG = {
  progress_scale: 12.0,
  time_penalty: 0.01,
  speed_reward_scale: 0.12,
  center_reward_scale: 0.08,
  center_reward_radius: 6.5,
  wall_penalty: 0.05,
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
  conflict_action_penalty: 0.05,
  yaw_speed_penalty: 0.01,
  yaw_speed_limit: 18.0,
  checkpoint_reward: 2.0,
  goal_reward: 12.0,
  stagnation_penalty: -1.0,
  max_stagnation_steps: 80,
};
const INTEGER_REWARD_KEYS = new Set(["max_stagnation_steps", "spin_loop_straight_limit", "spin_loop_curve_limit"]);

const dom = {
  simulatorStatus: document.getElementById("simulatorStatus"),
  trainingStatus: document.getElementById("trainingStatus"),
  interactiveStatus: document.getElementById("interactiveStatus"),
  trackSelect: document.getElementById("trackSelect"),
  loadTrackButton: document.getElementById("loadTrackButton"),
  loadDraftButton: document.getElementById("loadDraftButton"),
  saveTrackButton: document.getElementById("saveTrackButton"),
  saveAsTrackButton: document.getElementById("saveAsTrackButton"),
  newBlankButton: document.getElementById("newBlankButton"),
  newLoopButton: document.getElementById("newLoopButton"),
  validateTrackButton: document.getElementById("validateTrackButton"),
  validationOutput: document.getElementById("validationOutput"),
  layerSelect: document.getElementById("layerSelect"),
  tilePalette: document.getElementById("tilePalette"),
  toolSelect: document.getElementById("toolSelect"),
  undoButton: document.getElementById("undoButton"),
  redoButton: document.getElementById("redoButton"),
  netProfileSelect: document.getElementById("netProfileSelect"),
  episodeLimitInput: document.getElementById("episodeLimitInput"),
  tileSizeInput: document.getElementById("tileSizeInput"),
  rewardFields: document.getElementById("rewardFields"),
  canvasStats: document.getElementById("canvasStats"),
  fitViewButton: document.getElementById("fitViewButton"),
  centerViewButton: document.getElementById("centerViewButton"),
  canvasStage: document.getElementById("canvasStage"),
  editorCanvas: document.getElementById("editorCanvas"),
  spawnFields: document.getElementById("spawnFields"),
  goalFields: document.getElementById("goalFields"),
  spawnSetList: document.getElementById("spawnSetList"),
  removeSpawnSetButton: document.getElementById("removeSpawnSetButton"),
  spawnSetFields: document.getElementById("spawnSetFields"),
  checkpointList: document.getElementById("checkpointList"),
  removeCheckpointButton: document.getElementById("removeCheckpointButton"),
  checkpointFields: document.getElementById("checkpointFields"),
  centerlineList: document.getElementById("centerlineList"),
  removeCenterlinePointButton: document.getElementById("removeCenterlinePointButton"),
  centerlineUpButton: document.getElementById("centerlineUpButton"),
  centerlineDownButton: document.getElementById("centerlineDownButton"),
  centerlineFields: document.getElementById("centerlineFields"),
};

const state = {
  track: null,
  currentPath: "",
  dirty: false,
  tracks: [],
  netProfiles: [],
  selectedNetProfile: "",
  selectedSpawnSetIndex: 0,
  selectedCheckpointIndex: 0,
  selectedCenterlineIndex: 0,
  tileBrush: "B",
  layer: "tiles",
  tool: "brush",
  history: [],
  future: [],
  hoverWorld: null,
  drag: null,
  status: null,
  poller: null,
  view: {
    zoom: 24,
    offsetX: 0,
    offsetY: 0,
  },
  canvas: {
    width: 1,
    height: 1,
    dpr: 1,
  },
  ctx: dom.editorCanvas.getContext("2d"),
};

function init() {
  buildTilePalette();
  bindEvents();
  observeCanvas();
  updateDraftButton();
  void bootstrap();
}

function bindEvents() {
  window.addEventListener("mouseup", onCanvasMouseUp);
  window.addEventListener("resize", () => {
    syncCanvasSize();
    renderEditor();
  });

  dom.loadTrackButton.addEventListener("click", () => {
    const path = dom.trackSelect.value;
    if (path) {
      void loadTrack(path, { fitView: true });
    }
  });
  dom.loadDraftButton.addEventListener("click", () => {
    void loadDraftTrack();
  });
  dom.saveTrackButton.addEventListener("click", () => {
    void saveTrack(false);
  });
  dom.saveAsTrackButton.addEventListener("click", () => {
    void saveTrack(true);
  });
  dom.newBlankButton.addEventListener("click", () => {
    void newTemplate("blank");
  });
  dom.newLoopButton.addEventListener("click", () => {
    void newTemplate("loop");
  });
  dom.validateTrackButton.addEventListener("click", () => {
    void validateCurrentTrack(true);
  });
  dom.layerSelect.addEventListener("change", () => {
    state.layer = dom.layerSelect.value;
    renderEditor();
  });
  dom.toolSelect.addEventListener("change", () => {
    state.tool = dom.toolSelect.value;
    renderEditor();
  });
  dom.undoButton.addEventListener("click", undoTrackEdit);
  dom.redoButton.addEventListener("click", redoTrackEdit);
  dom.fitViewButton.addEventListener("click", fitTrackInView);
  dom.centerViewButton.addEventListener("click", centerTrackInView);
  dom.trackSelect.addEventListener("change", refreshCanvasStats);
  dom.netProfileSelect.addEventListener("change", () => {
    state.selectedNetProfile = dom.netProfileSelect.value;
  });
  dom.spawnSetList.addEventListener("change", () => {
    state.selectedSpawnSetIndex = Number(dom.spawnSetList.value || 0);
    renderInspector();
    renderEditor();
  });
  dom.checkpointList.addEventListener("change", () => {
    state.selectedCheckpointIndex = Number(dom.checkpointList.value || 0);
    renderInspector();
    renderEditor();
  });
  dom.centerlineList.addEventListener("change", () => {
    state.selectedCenterlineIndex = Number(dom.centerlineList.value || 0);
    renderInspector();
    renderEditor();
  });
  dom.episodeLimitInput.addEventListener("change", () => {
    mutateTrack((track) => {
      track.episode_limit = Math.max(1, Math.round(Common.toNumber(dom.episodeLimitInput.value, track.episode_limit)));
    });
  });
  dom.tileSizeInput.addEventListener("change", () => {
    mutateTrack((track) => {
      track.tile_size = Math.max(0.1, Common.toNumber(dom.tileSizeInput.value, track.tile_size));
    });
  });
  dom.removeSpawnSetButton.addEventListener("click", () => {
    mutateTrack((track) => {
      if (track.spawn_set.length <= 1) {
        throw new Error("出生点集合至少需要保留一个条目。");
      }
      track.spawn_set.splice(state.selectedSpawnSetIndex, 1);
      state.selectedSpawnSetIndex = clampIndex(state.selectedSpawnSetIndex, track.spawn_set.length);
    });
  });
  dom.removeCheckpointButton.addEventListener("click", () => {
    mutateTrack((track) => {
      if (!track.checkpoints.length) {
        return;
      }
      track.checkpoints.splice(state.selectedCheckpointIndex, 1);
      state.selectedCheckpointIndex = clampIndex(state.selectedCheckpointIndex, track.checkpoints.length);
    });
  });
  dom.removeCenterlinePointButton.addEventListener("click", () => {
    mutateTrack((track) => {
      if (track.centerline.length <= 2) {
        throw new Error("中心线至少需要保留两个点。");
      }
      track.centerline.splice(state.selectedCenterlineIndex, 1);
      state.selectedCenterlineIndex = clampIndex(state.selectedCenterlineIndex, track.centerline.length);
    });
  });
  dom.centerlineUpButton.addEventListener("click", () => {
    mutateTrack((track) => {
      const index = state.selectedCenterlineIndex;
      if (index <= 0 || index >= track.centerline.length) {
        return;
      }
      const item = track.centerline[index];
      track.centerline.splice(index, 1);
      track.centerline.splice(index - 1, 0, item);
      state.selectedCenterlineIndex = index - 1;
    });
  });
  dom.centerlineDownButton.addEventListener("click", () => {
    mutateTrack((track) => {
      const index = state.selectedCenterlineIndex;
      if (index < 0 || index >= track.centerline.length - 1) {
        return;
      }
      const item = track.centerline[index];
      track.centerline.splice(index, 1);
      track.centerline.splice(index + 1, 0, item);
      state.selectedCenterlineIndex = index + 1;
    });
  });

  dom.editorCanvas.addEventListener("contextmenu", (event) => event.preventDefault());
  dom.editorCanvas.addEventListener("mousedown", onCanvasMouseDown);
  dom.editorCanvas.addEventListener("mousemove", onCanvasMouseMove);
  dom.editorCanvas.addEventListener("mouseup", onCanvasMouseUp);
  dom.editorCanvas.addEventListener("mouseleave", onCanvasMouseLeave);
  dom.editorCanvas.addEventListener("wheel", onCanvasWheel, { passive: false });
}

function observeCanvas() {
  syncCanvasSize();
  const observer = new ResizeObserver(() => {
    syncCanvasSize();
    renderEditor();
  });
  observer.observe(dom.canvasStage);
}

async function bootstrap() {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSelect();
    populateNetProfileSelect();
    if (state.tracks.length) {
      await loadTrack(state.tracks[0], { fitView: true, suppressConfirm: true });
    } else {
      const draft = Common.loadDraftTrack();
      if (draft) {
        state.currentPath = draft.path || "";
        setTrack(draft.track, { dirty: true, fitView: true });
        dom.validationOutput.textContent = "已载入编辑器草稿。";
      } else {
        await newTemplate("loop", { suppressConfirm: true });
      }
    }
  } catch (error) {
    dom.validationOutput.textContent = `初始化失败：${Common.formatError(error)}`;
  }
  startPolling();
}

function startPolling() {
  stopPolling();
  state.poller = window.setInterval(() => {
    void pollStatus();
  }, 1800);
}

function stopPolling() {
  if (state.poller) {
    window.clearInterval(state.poller);
    state.poller = null;
  }
}

async function pollStatus() {
  try {
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSelect();
    populateNetProfileSelect();
    updateDraftButton();
  } catch (error) {
    console.error(error);
  }
}

function applyStatus(status) {
  state.status = status;
  state.tracks = status.tracks || [];
  state.netProfiles = status.net_profiles || [];
  Common.updateStatusPills(status, {
    simulator: dom.simulatorStatus,
    training: dom.trainingStatus,
    interactive: dom.interactiveStatus,
  });
}

function populateTrackSelect() {
  dom.trackSelect.innerHTML = "";
  if (!state.tracks.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "(no tracks)";
    dom.trackSelect.appendChild(option);
    return;
  }
  for (const path of state.tracks) {
    const option = document.createElement("option");
    option.value = path;
    option.textContent = path;
    dom.trackSelect.appendChild(option);
  }
  if (state.currentPath && state.tracks.includes(state.currentPath)) {
    dom.trackSelect.value = state.currentPath;
  }
}

function populateNetProfileSelect() {
  dom.netProfileSelect.innerHTML = "";
  for (const path of state.netProfiles) {
    const option = document.createElement("option");
    option.value = path;
    option.textContent = path;
    dom.netProfileSelect.appendChild(option);
  }
  const fallback =
    state.selectedNetProfile ||
    (state.netProfiles.includes("examples/net_profile_low_latency.json")
      ? "examples/net_profile_low_latency.json"
      : state.netProfiles[0] || "");
  state.selectedNetProfile = fallback;
  if (fallback) {
    dom.netProfileSelect.value = fallback;
  }
}

function updateDraftButton() {
  const draft = Common.loadDraftTrack();
  dom.loadDraftButton.disabled = !draft;
  dom.loadDraftButton.textContent = draft ? "载入草稿" : "没有草稿";
  dom.loadDraftButton.title = draft && draft.path ? draft.path : "";
}

async function loadTrack(path, options = {}) {
  if (!path) {
    return;
  }
  if (!options.suppressConfirm && !confirmDiscardDirty()) {
    return;
  }
  const payload = await Common.apiGet(`/api/tracks?path=${encodeURIComponent(path)}`);
  state.currentPath = payload.path || path;
  setTrack(payload.track, {
    dirty: false,
    fitView: Boolean(options.fitView),
  });
  dom.trackSelect.value = state.currentPath;
  dom.validationOutput.textContent = `已加载 ${state.currentPath}`;
}

async function loadDraftTrack() {
  const draft = Common.loadDraftTrack();
  if (!draft) {
    return;
  }
  if (!confirmDiscardDirty()) {
    return;
  }
  state.currentPath = draft.path || "";
  setTrack(draft.track, {
    dirty: true,
    fitView: true,
  });
  dom.validationOutput.textContent = draft.path ? `已加载草稿：${draft.path}` : "已加载未保存草稿";
}

async function saveTrack(forcePrompt) {
  if (!state.track) {
    return;
  }
  let path = state.currentPath;
  if (forcePrompt || !path) {
    path = window.prompt("请输入保存路径（相对项目目录的 .json 路径）", path || "tracks/custom_track.json") || "";
  }
  if (!path) {
    return;
  }
  if (!path.toLowerCase().endsWith(".json")) {
    path += ".json";
  }
  try {
    const response = await Common.apiJson("PUT", "/api/tracks", { path, track: state.track });
    state.currentPath = response.path;
    state.dirty = false;
    Common.saveDraftTrack(state.track, state.currentPath);
    const status = await Common.apiGet("/api/status");
    applyStatus(status);
    populateTrackSelect();
    dom.trackSelect.value = state.currentPath;
    dom.validationOutput.textContent = formatValidation(response.validation, `已保存 ${state.currentPath}`);
    refreshCanvasStats();
    updateDocumentTitle();
    updateDraftButton();
  } catch (error) {
    dom.validationOutput.textContent = `保存失败：${Common.formatError(error)}`;
  }
}

async function newTemplate(kind, options = {}) {
  if (!options.suppressConfirm && !confirmDiscardDirty()) {
    return;
  }
  const payload = await Common.apiJson("POST", "/api/tracks/template", {
    kind,
    width: 256,
    height: 256,
  });
  state.currentPath = "";
  setTrack(payload.track, {
    dirty: true,
    fitView: true,
  });
  dom.validationOutput.textContent = `已创建 ${kind === "blank" ? "空白" : "环形"} 模板 256x256`;
}

async function validateCurrentTrack(showOutput) {
  if (!state.track) {
    return null;
  }
  try {
    const payload = await Common.apiJson("POST", "/api/validate-track", { track: state.track });
    state.track = normalizeTrack(payload.track);
    clampSelections();
    persistDraft();
    renderTrackForms();
    renderInspector();
    renderEditor();
    if (showOutput) {
      dom.validationOutput.textContent = formatValidation(payload.validation, "赛道校验完成");
    }
    return payload.validation;
  } catch (error) {
    if (showOutput) {
      dom.validationOutput.textContent = `校验失败：${Common.formatError(error)}`;
    }
    throw error;
  }
}

function setTrack(track, options = {}) {
  state.track = normalizeTrack(track);
  state.history = [];
  state.future = [];
  state.dirty = Boolean(options.dirty);
  state.selectedSpawnSetIndex = 0;
  state.selectedCheckpointIndex = 0;
  state.selectedCenterlineIndex = 0;
  renderTrackForms();
  renderInspector();
  if (options.fitView) {
    fitTrackInView();
  } else {
    renderEditor();
  }
  persistDraft();
  refreshCanvasStats();
  updateDocumentTitle();
  updateDraftButton();
}

function normalizeTrack(track) {
  const source = Common.cloneValue(track || {});
  const width = Math.max(8, Math.round(Common.toNumber(source.width, 256)));
  const height = Math.max(8, Math.round(Common.toNumber(source.height, 256)));
  const tileSize = Math.max(0.1, Common.toNumber(source.tile_size, 1.0));
  const rows = Array.isArray(source.tiles) ? source.tiles.map((row) => String(row || "")) : [];
  const tiles = [];
  for (let z = 0; z < height; z += 1) {
    let row = rows[z] || "";
    if (row.length < width) {
      row += ".".repeat(width - row.length);
    }
    if (row.length > width) {
      row = row.slice(0, width);
    }
    tiles.push(row.split("").map(normalizeTileSymbol).join(""));
  }

  const spawn = normalizeSpawn(source.spawn, width, height, tileSize);
  const spawnSet = Array.isArray(source.spawn_set) && source.spawn_set.length
    ? source.spawn_set.map((item) => normalizeSpawn(item, width, height, tileSize, spawn))
    : [Common.cloneValue(spawn)];
  const goalSource = source.goal || {};
  const goal = {
    x: Common.toNumber(goalSource.x, width * tileSize * 0.5),
    z: Common.toNumber(goalSource.z, height * tileSize * 0.5),
    radius: Math.max(0.25, Common.toNumber(goalSource.radius, Math.max(0.5, tileSize * 2))),
  };
  const checkpoints = Array.isArray(source.checkpoints)
    ? source.checkpoints.map((checkpoint) => ({
        x: Common.toNumber(checkpoint.x, goal.x),
        z: Common.toNumber(checkpoint.z, goal.z),
        radius: Math.max(0.25, Common.toNumber(checkpoint.radius, Math.max(0.5, tileSize * 2))),
        reward: Common.toNumber(checkpoint.reward, 2.0),
      }))
    : [];
  const centerlineRaw = Array.isArray(source.centerline) ? source.centerline : [];
  const centerline = centerlineRaw
    .filter((point) => Array.isArray(point) && point.length >= 2)
    .map((point) => [Common.toNumber(point[0], spawn.x), Common.toNumber(point[1], spawn.z)]);
  if (centerline.length < 2) {
    centerline.splice(0, centerline.length, [spawn.x, spawn.z], [goal.x, goal.z]);
  }
  const rewardConfigSource = source.reward_config || {};
  const rewardConfig = {};
  for (const [key, fallback] of Object.entries(DEFAULT_REWARD_CONFIG)) {
    rewardConfig[key] = INTEGER_REWARD_KEYS.has(key)
      ? Math.max(1, Math.round(Common.toNumber(rewardConfigSource[key], fallback)))
      : Common.toNumber(rewardConfigSource[key], fallback);
  }
  return {
    width,
    height,
    tile_size: tileSize,
    tiles,
    spawn,
    spawn_set: spawnSet,
    goal,
    checkpoints,
    centerline,
    reward_config: rewardConfig,
    episode_limit: Math.max(1, Math.round(Common.toNumber(source.episode_limit, 1200))),
  };
}

function normalizeSpawn(source, width, height, tileSize, fallback) {
  const base = fallback || {
    x: width * tileSize * 0.5,
    z: height * tileSize * 0.5,
    yaw_deg: 0.0,
  };
  const item = source || {};
  return {
    x: Common.toNumber(item.x, base.x),
    z: Common.toNumber(item.z, base.z),
    yaw_deg: Common.toNumber(item.yaw_deg, base.yaw_deg),
  };
}

function normalizeTileSymbol(symbol) {
  if (symbol === "P") {
    return "I";
  }
  if (symbol === " ") {
    return ".";
  }
  return TILE_LOOKUP[symbol] ? symbol : ".";
}

function renderTrackForms() {
  if (!state.track) {
    return;
  }
  dom.episodeLimitInput.value = String(state.track.episode_limit);
  dom.tileSizeInput.value = Common.formatNumber(state.track.tile_size, 2);
  renderFieldGrid(dom.rewardFields, REWARD_FIELDS.map(([key, label]) => ({
    label,
    value: INTEGER_REWARD_KEYS.has(key)
      ? String(state.track.reward_config[key])
      : Common.formatNumber(state.track.reward_config[key], 3),
    step: INTEGER_REWARD_KEYS.has(key) ? "1" : "0.01",
    onChange: (value) => {
      mutateTrack((track) => {
        track.reward_config[key] = INTEGER_REWARD_KEYS.has(key)
          ? Math.max(1, Math.round(Common.toNumber(value, track.reward_config[key])))
          : Common.toNumber(value, track.reward_config[key]);
      });
    },
  })));
}

function renderInspector() {
  if (!state.track) {
    return;
  }
  clampSelections();
  renderFieldGrid(dom.spawnFields, [
    numberField("X", state.track.spawn.x, (value) => {
      mutateTrack((track) => {
        track.spawn.x = Common.toNumber(value, track.spawn.x);
      });
    }),
    numberField("Z", state.track.spawn.z, (value) => {
      mutateTrack((track) => {
        track.spawn.z = Common.toNumber(value, track.spawn.z);
      });
    }),
    numberField("朝向", state.track.spawn.yaw_deg, (value) => {
      mutateTrack((track) => {
        track.spawn.yaw_deg = Common.toNumber(value, track.spawn.yaw_deg);
      });
    }),
  ]);
  renderFieldGrid(dom.goalFields, [
    numberField("X", state.track.goal.x, (value) => {
      mutateTrack((track) => {
        track.goal.x = Common.toNumber(value, track.goal.x);
      });
    }),
    numberField("Z", state.track.goal.z, (value) => {
      mutateTrack((track) => {
        track.goal.z = Common.toNumber(value, track.goal.z);
      });
    }),
    numberField("半径", state.track.goal.radius, (value) => {
      mutateTrack((track) => {
        track.goal.radius = Math.max(0.25, Common.toNumber(value, track.goal.radius));
      });
    }),
  ]);

  populateList(dom.spawnSetList, state.track.spawn_set, state.selectedSpawnSetIndex, (item, index) => {
    return `#${index} (${Common.formatNumber(item.x, 1)}, ${Common.formatNumber(item.z, 1)})`;
  });
  const selectedSpawn = state.track.spawn_set[state.selectedSpawnSetIndex] || state.track.spawn_set[0];
  renderFieldGrid(dom.spawnSetFields, selectedSpawn ? [
    numberField("X", selectedSpawn.x, (value) => {
      mutateTrack((track) => {
        track.spawn_set[state.selectedSpawnSetIndex].x = Common.toNumber(value, selectedSpawn.x);
      });
    }),
    numberField("Z", selectedSpawn.z, (value) => {
      mutateTrack((track) => {
        track.spawn_set[state.selectedSpawnSetIndex].z = Common.toNumber(value, selectedSpawn.z);
      });
    }),
    numberField("朝向", selectedSpawn.yaw_deg, (value) => {
      mutateTrack((track) => {
        track.spawn_set[state.selectedSpawnSetIndex].yaw_deg = Common.toNumber(value, selectedSpawn.yaw_deg);
      });
    }),
  ] : []);

  populateList(dom.checkpointList, state.track.checkpoints, state.selectedCheckpointIndex, (item, index) => {
    return `#${index} (${Common.formatNumber(item.x, 1)}, ${Common.formatNumber(item.z, 1)})`;
  });
  const selectedCheckpoint = state.track.checkpoints[state.selectedCheckpointIndex] || null;
  renderFieldGrid(dom.checkpointFields, selectedCheckpoint ? [
    numberField("X", selectedCheckpoint.x, (value) => {
      mutateTrack((track) => {
        track.checkpoints[state.selectedCheckpointIndex].x = Common.toNumber(value, selectedCheckpoint.x);
      });
    }),
    numberField("Z", selectedCheckpoint.z, (value) => {
      mutateTrack((track) => {
        track.checkpoints[state.selectedCheckpointIndex].z = Common.toNumber(value, selectedCheckpoint.z);
      });
    }),
    numberField("半径", selectedCheckpoint.radius, (value) => {
      mutateTrack((track) => {
        track.checkpoints[state.selectedCheckpointIndex].radius = Math.max(0.25, Common.toNumber(value, selectedCheckpoint.radius));
      });
    }),
    numberField("奖励", selectedCheckpoint.reward, (value) => {
      mutateTrack((track) => {
        track.checkpoints[state.selectedCheckpointIndex].reward = Common.toNumber(value, selectedCheckpoint.reward);
      });
    }),
  ] : []);

  populateList(dom.centerlineList, state.track.centerline, state.selectedCenterlineIndex, (item, index) => {
    return `#${index} (${Common.formatNumber(item[0], 1)}, ${Common.formatNumber(item[1], 1)})`;
  });
  const selectedPoint = state.track.centerline[state.selectedCenterlineIndex] || null;
  renderFieldGrid(dom.centerlineFields, selectedPoint ? [
    numberField("X", selectedPoint[0], (value) => {
      mutateTrack((track) => {
        track.centerline[state.selectedCenterlineIndex][0] = Common.toNumber(value, selectedPoint[0]);
      });
    }),
    numberField("Z", selectedPoint[1], (value) => {
      mutateTrack((track) => {
        track.centerline[state.selectedCenterlineIndex][1] = Common.toNumber(value, selectedPoint[1]);
      });
    }),
  ] : []);
}

function numberField(label, value, onChange) {
  return {
    label,
    value: Common.formatNumber(value, 3),
    step: "0.1",
    onChange,
  };
}

function renderFieldGrid(container, fields) {
  container.innerHTML = "";
  for (const field of fields) {
    const label = document.createElement("label");
    label.textContent = field.label;
    const input = document.createElement("input");
    input.type = "number";
    input.step = field.step;
    input.value = field.value;
    input.addEventListener("change", () => field.onChange(input.value));
    container.appendChild(label);
    container.appendChild(input);
  }
}

function populateList(element, items, selectedIndex, formatter) {
  element.innerHTML = "";
  if (!items.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "(none)";
    element.appendChild(option);
    return;
  }
  items.forEach((item, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = formatter(item, index);
    option.selected = index === selectedIndex;
    element.appendChild(option);
  });
}

function mutateTrack(mutator) {
  if (!state.track) {
    return;
  }
  const snapshot = Common.cloneValue(state.track);
  try {
    captureUndoSnapshot();
    mutator(state.track);
    state.track = normalizeTrack(state.track);
    clampSelections();
    state.dirty = true;
    persistDraft();
    renderTrackForms();
    renderInspector();
    refreshCanvasStats();
    updateDocumentTitle();
    renderEditor();
  } catch (error) {
    state.track = normalizeTrack(snapshot);
    state.history.pop();
    dom.validationOutput.textContent = Common.formatError(error);
    renderTrackForms();
    renderInspector();
    renderEditor();
  }
}

function captureUndoSnapshot() {
  state.history.push(Common.cloneValue(state.track));
  if (state.history.length > 80) {
    state.history.shift();
  }
  state.future = [];
}

function undoTrackEdit() {
  if (!state.history.length) {
    return;
  }
  state.future.push(Common.cloneValue(state.track));
  state.track = normalizeTrack(state.history.pop());
  state.dirty = true;
  persistDraft();
  renderTrackForms();
  renderInspector();
  refreshCanvasStats();
  updateDocumentTitle();
  renderEditor();
}

function redoTrackEdit() {
  if (!state.future.length) {
    return;
  }
  state.history.push(Common.cloneValue(state.track));
  state.track = normalizeTrack(state.future.pop());
  state.dirty = true;
  persistDraft();
  renderTrackForms();
  renderInspector();
  refreshCanvasStats();
  updateDocumentTitle();
  renderEditor();
}

function clampSelections() {
  if (!state.track) {
    return;
  }
  if (!state.track.spawn_set.length) {
    state.track.spawn_set.push(Common.cloneValue(state.track.spawn));
  }
  if (state.track.centerline.length < 2) {
    state.track.centerline = [
      [state.track.spawn.x, state.track.spawn.z],
      [state.track.goal.x, state.track.goal.z],
    ];
  }
  state.selectedSpawnSetIndex = clampIndex(state.selectedSpawnSetIndex, state.track.spawn_set.length);
  state.selectedCheckpointIndex = clampIndex(state.selectedCheckpointIndex, state.track.checkpoints.length);
  state.selectedCenterlineIndex = clampIndex(state.selectedCenterlineIndex, state.track.centerline.length);
}

function clampIndex(index, length) {
  if (!length) {
    return 0;
  }
  return Math.max(0, Math.min(length - 1, Number.isFinite(index) ? index : 0));
}

function syncCanvasSize() {
  const rect = dom.canvasStage.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  state.canvas.width = Math.max(1, rect.width);
  state.canvas.height = Math.max(1, rect.height);
  state.canvas.dpr = dpr;
  if (dom.editorCanvas.width !== width || dom.editorCanvas.height !== height) {
    dom.editorCanvas.width = width;
    dom.editorCanvas.height = height;
  }
}

function fitTrackInView() {
  if (!state.track) {
    return;
  }
  syncCanvasSize();
  const worldWidth = state.track.width * state.track.tile_size;
  const worldHeight = state.track.height * state.track.tile_size;
  const padding = 36;
  const zoom = Math.max(
    0.08,
    Math.min(
      (state.canvas.width - padding * 2) / Math.max(1, worldWidth),
      (state.canvas.height - padding * 2) / Math.max(1, worldHeight)
    )
  );
  state.view.zoom = zoom;
  centerTrackInView();
}

function centerTrackInView() {
  if (!state.track) {
    return;
  }
  const worldWidth = state.track.width * state.track.tile_size;
  const worldHeight = state.track.height * state.track.tile_size;
  state.view.offsetX = (state.canvas.width - worldWidth * state.view.zoom) * 0.5;
  state.view.offsetY = (state.canvas.height - worldHeight * state.view.zoom) * 0.5;
  renderEditor();
}

function renderEditor() {
  syncCanvasSize();
  const ctx = state.ctx;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, dom.editorCanvas.width, dom.editorCanvas.height);
  ctx.scale(state.canvas.dpr, state.canvas.dpr);
  drawEditorBackground(ctx, state.canvas.width, state.canvas.height);
  if (!state.track) {
    ctx.fillStyle = "#4c5967";
    ctx.font = "16px Consolas, monospace";
    ctx.fillText("暂无赛道", 24, 32);
    refreshCanvasStats();
    return;
  }
  const width = state.canvas.width;
  const height = state.canvas.height;
  const tileSizePx = state.track.tile_size * state.view.zoom;
  const startCellX = Math.max(0, Math.floor(screenToWorldX(0) / state.track.tile_size));
  const endCellX = Math.min(state.track.width - 1, Math.ceil(screenToWorldX(width) / state.track.tile_size));
  const startCellZ = Math.max(0, Math.floor(screenToWorldZ(0) / state.track.tile_size));
  const endCellZ = Math.min(state.track.height - 1, Math.ceil(screenToWorldZ(height) / state.track.tile_size));

  for (let z = startCellZ; z <= endCellZ; z += 1) {
    const row = state.track.tiles[z];
    for (let x = startCellX; x <= endCellX; x += 1) {
      const tile = TILE_LOOKUP[row[x]] || TILE_LOOKUP["."];
      const topLeft = worldToScreen(x * state.track.tile_size, z * state.track.tile_size);
      ctx.fillStyle = tile.color;
      ctx.fillRect(topLeft.x, topLeft.y, tileSizePx + 0.5, tileSizePx + 0.5);
    }
  }

  if (tileSizePx >= 10) {
    ctx.strokeStyle = "rgba(29, 37, 45, 0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = startCellX; x <= endCellX + 1; x += 1) {
      const px = state.view.offsetX + x * state.track.tile_size * state.view.zoom;
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
    }
    for (let z = startCellZ; z <= endCellZ + 1; z += 1) {
      const py = state.view.offsetY + z * state.track.tile_size * state.view.zoom;
      ctx.moveTo(0, py);
      ctx.lineTo(width, py);
    }
    ctx.stroke();
  }

  drawTrackObjects(ctx);
  drawDragOverlay(ctx);
  refreshCanvasStats();
}

function drawEditorBackground(ctx, width, height) {
  ctx.fillStyle = "#f8f5ee";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(29, 37, 45, 0.05)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 0; x <= width; x += 32) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = 0; y <= height; y += 32) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();
}

function drawTrackObjects(ctx) {
  drawCenterline(ctx);
  drawGoal(ctx);
  drawCheckpoints(ctx);
  drawSpawnSet(ctx);
  drawSpawn(ctx);
}

function drawSpawn(ctx) {
  drawBoatArrow(ctx, state.track.spawn, "#f2672c", 15, 2.5, state.layer === "spawn");
}

function drawSpawnSet(ctx) {
  state.track.spawn_set.forEach((spawn, index) => {
    const screen = worldToScreen(spawn.x, spawn.z);
    ctx.beginPath();
    ctx.fillStyle = index === state.selectedSpawnSetIndex ? "#f2672c" : "rgba(210, 97, 42, 0.75)";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.arc(screen.x, screen.y, index === state.selectedSpawnSetIndex ? 7 : 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
}

function drawGoal(ctx) {
  const screen = worldToScreen(state.track.goal.x, state.track.goal.z);
  ctx.beginPath();
  ctx.fillStyle = "rgba(45, 127, 73, 0.16)";
  ctx.strokeStyle = "#2d7f49";
  ctx.lineWidth = 3;
  ctx.arc(screen.x, screen.y, state.track.goal.radius * state.view.zoom, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawCheckpoints(ctx) {
  state.track.checkpoints.forEach((checkpoint, index) => {
    const screen = worldToScreen(checkpoint.x, checkpoint.z);
    ctx.beginPath();
    ctx.fillStyle = index === state.selectedCheckpointIndex ? "rgba(208, 97, 42, 0.22)" : "rgba(208, 97, 42, 0.12)";
    ctx.strokeStyle = index === state.selectedCheckpointIndex ? "#d0612a" : "rgba(208, 97, 42, 0.72)";
    ctx.lineWidth = 2;
    ctx.arc(screen.x, screen.y, checkpoint.radius * state.view.zoom, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
}

function drawCenterline(ctx) {
  if (state.track.centerline.length < 2) {
    return;
  }
  ctx.strokeStyle = "rgba(13, 124, 134, 0.92)";
  ctx.lineWidth = 3;
  ctx.beginPath();
  state.track.centerline.forEach((point, index) => {
    const screen = worldToScreen(point[0], point[1]);
    if (index === 0) {
      ctx.moveTo(screen.x, screen.y);
    } else {
      ctx.lineTo(screen.x, screen.y);
    }
  });
  ctx.stroke();
  state.track.centerline.forEach((point, index) => {
    const screen = worldToScreen(point[0], point[1]);
    ctx.beginPath();
    ctx.fillStyle = index === state.selectedCenterlineIndex ? "#0d7c86" : "#ffffff";
    ctx.strokeStyle = "#0d7c86";
    ctx.lineWidth = 2;
    ctx.arc(screen.x, screen.y, index === state.selectedCenterlineIndex ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
}

function drawBoatArrow(ctx, item, color, size, width, highlight) {
  const screen = worldToScreen(item.x, item.z);
  const yawRad = (Common.toNumber(item.yaw_deg, 0) * Math.PI) / 180;
  const tip = {
    x: screen.x + Math.sin(-yawRad) * size,
    y: screen.y + Math.cos(yawRad) * size,
  };
  const left = {
    x: screen.x + Math.sin(-yawRad + Math.PI * 0.75) * size * 0.65,
    y: screen.y + Math.cos(yawRad - Math.PI * 0.75) * size * 0.65,
  };
  const right = {
    x: screen.x + Math.sin(-yawRad - Math.PI * 0.75) * size * 0.65,
    y: screen.y + Math.cos(yawRad + Math.PI * 0.75) * size * 0.65,
  };
  ctx.beginPath();
  ctx.moveTo(tip.x, tip.y);
  ctx.lineTo(left.x, left.y);
  ctx.lineTo(right.x, right.y);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = highlight ? "#ffffff" : "rgba(29, 37, 45, 0.7)";
  ctx.lineWidth = width;
  ctx.stroke();
}

function drawDragOverlay(ctx) {
  if (!state.drag || state.drag.kind !== "tile-rect" || !state.drag.currentCell) {
    return;
  }
  const bounds = normalizedRect(state.drag.startCell, state.drag.currentCell);
  const start = worldToScreen(bounds.minX * state.track.tile_size, bounds.minZ * state.track.tile_size);
  const size = {
    width: (bounds.maxX - bounds.minX + 1) * state.track.tile_size * state.view.zoom,
    height: (bounds.maxZ - bounds.minZ + 1) * state.track.tile_size * state.view.zoom,
  };
  ctx.fillStyle = "rgba(13, 124, 134, 0.12)";
  ctx.strokeStyle = "rgba(13, 124, 134, 0.88)";
  ctx.lineWidth = 2;
  ctx.fillRect(start.x, start.y, size.width, size.height);
  ctx.strokeRect(start.x, start.y, size.width, size.height);
}

function refreshCanvasStats() {
  if (!state.track) {
    dom.canvasStats.textContent = "暂无赛道";
    return;
  }
  const pathText = state.currentPath || "(unsaved)";
  const hoverText = state.hoverWorld
    ? ` | 指针 ${Common.formatNumber(state.hoverWorld.x, 2)}, ${Common.formatNumber(state.hoverWorld.z, 2)}`
    : "";
  const dirtyText = state.dirty ? " | 已修改" : "";
  dom.canvasStats.textContent =
    `${pathText} | ${state.track.width}x${state.track.height} | 地块 ${Common.formatNumber(state.track.tile_size, 2)} | 缩放 ${Common.formatNumber(state.view.zoom, 3)}${dirtyText}${hoverText}`;
}

function updateDocumentTitle() {
  const path = state.currentPath || "未命名";
  document.title = `${state.dirty ? "* " : ""}${path} - 冰船 AI 赛道编辑器`;
}

function onCanvasMouseDown(event) {
  if (!state.track) {
    return;
  }
  const point = pointerFromEvent(event);
  if (event.button === 2) {
    state.drag = {
      kind: "pan",
      startX: point.x,
      startY: point.y,
      baseOffsetX: state.view.offsetX,
      baseOffsetY: state.view.offsetY,
    };
    return;
  }
  if (event.button !== 0) {
    return;
  }
  const world = screenToWorld(point.x, point.y);
  const cell = worldToCell(world.x, world.z);
  state.hoverWorld = world;
  if (state.layer === "tiles") {
    if (state.tool === "rect") {
      state.drag = {
        kind: "tile-rect",
        startCell: cell,
        currentCell: cell,
      };
      renderEditor();
      return;
    }
    state.drag = {
      kind: "tile-brush",
      lastCellKey: "",
      undoCaptured: false,
    };
    applyTileBrush(cell);
    return;
  }
  handleObjectMouseDown(world, point);
}

function onCanvasMouseMove(event) {
  const point = pointerFromEvent(event);
  const world = screenToWorld(point.x, point.y);
  state.hoverWorld = world;
  if (!state.drag) {
    refreshCanvasStats();
    renderEditor();
    return;
  }
  if (state.drag.kind === "pan") {
    state.view.offsetX = state.drag.baseOffsetX + (point.x - state.drag.startX);
    state.view.offsetY = state.drag.baseOffsetY + (point.y - state.drag.startY);
    renderEditor();
    return;
  }
  if (state.drag.kind === "tile-brush") {
    applyTileBrush(worldToCell(world.x, world.z));
    return;
  }
  if (state.drag.kind === "tile-rect") {
    state.drag.currentCell = worldToCell(world.x, world.z);
    renderEditor();
    return;
  }
  if (state.drag.kind === "object-move") {
    moveDraggedObject(world);
  }
}

function onCanvasMouseUp(event) {
  if (!state.drag) {
    return;
  }
  if (event.button === 2 && state.drag.kind === "pan") {
    state.drag = null;
    return;
  }
  if (state.drag.kind === "tile-rect" && state.track) {
    const bounds = normalizedRect(state.drag.startCell, state.drag.currentCell);
    mutateTrack((track) => {
      for (let z = bounds.minZ; z <= bounds.maxZ; z += 1) {
        for (let x = bounds.minX; x <= bounds.maxX; x += 1) {
          setTrackTile(track, x, z, state.tileBrush);
        }
      }
    });
  }
  state.drag = null;
  renderEditor();
}

function onCanvasMouseLeave() {
  state.hoverWorld = null;
  if (state.drag && state.drag.kind === "tile-brush") {
    state.drag = null;
  }
  refreshCanvasStats();
}

function onCanvasWheel(event) {
  event.preventDefault();
  if (!state.track) {
    return;
  }
  const point = pointerFromEvent(event);
  const before = screenToWorld(point.x, point.y);
  const factor = event.deltaY < 0 ? 1.12 : 0.9;
  state.view.zoom = Math.max(0.04, Math.min(256, state.view.zoom * factor));
  state.view.offsetX = point.x - before.x * state.view.zoom;
  state.view.offsetY = point.y - before.z * state.view.zoom;
  renderEditor();
}

function handleObjectMouseDown(world, point) {
  const snapped = snapWorld(world.x, world.z);
  if (state.layer === "spawn") {
    mutateTrack((track) => {
      track.spawn.x = snapped.x;
      track.spawn.z = snapped.z;
    });
    state.drag = { kind: "object-move", target: { layer: "spawn" }, undoCaptured: true };
    return;
  }
  if (state.layer === "goal") {
    mutateTrack((track) => {
      track.goal.x = snapped.x;
      track.goal.z = snapped.z;
    });
    state.drag = { kind: "object-move", target: { layer: "goal" }, undoCaptured: true };
    return;
  }
  if (state.layer === "spawn_set") {
    const hit = nearestSpawnSetIndex(point.x, point.y);
    if (hit.index >= 0 && hit.distance <= 12) {
      state.selectedSpawnSetIndex = hit.index;
    } else {
      mutateTrack((track) => {
        track.spawn_set.push({
          x: snapped.x,
          z: snapped.z,
          yaw_deg: track.spawn.yaw_deg,
        });
        state.selectedSpawnSetIndex = track.spawn_set.length - 1;
      });
    }
    renderInspector();
    state.drag = { kind: "object-move", target: { layer: "spawn_set", index: state.selectedSpawnSetIndex }, undoCaptured: false };
    renderEditor();
    return;
  }
  if (state.layer === "checkpoints") {
    const hit = nearestCheckpointIndex(point.x, point.y);
    if (hit.index >= 0 && hit.distance <= 14) {
      state.selectedCheckpointIndex = hit.index;
    } else {
      mutateTrack((track) => {
        track.checkpoints.push({
          x: snapped.x,
          z: snapped.z,
          radius: Math.max(0.5, track.tile_size * 2),
          reward: track.reward_config.checkpoint_reward,
        });
        state.selectedCheckpointIndex = track.checkpoints.length - 1;
      });
    }
    renderInspector();
    state.drag = { kind: "object-move", target: { layer: "checkpoints", index: state.selectedCheckpointIndex }, undoCaptured: false };
    renderEditor();
    return;
  }
  if (state.layer === "centerline") {
    const pointHit = nearestCenterlinePointIndex(point.x, point.y);
    if (pointHit.index >= 0 && pointHit.distance <= 14) {
      state.selectedCenterlineIndex = pointHit.index;
    } else {
      const segment = nearestCenterlineSegment(world.x, world.z);
      mutateTrack((track) => {
        const insertAt = segment.index >= 0 ? segment.index + 1 : track.centerline.length;
        track.centerline.splice(insertAt, 0, [snapped.x, snapped.z]);
        state.selectedCenterlineIndex = insertAt;
      });
    }
    renderInspector();
    state.drag = { kind: "object-move", target: { layer: "centerline", index: state.selectedCenterlineIndex }, undoCaptured: false };
    renderEditor();
  }
}

function moveDraggedObject(world) {
  if (!state.track || !state.drag || state.drag.kind !== "object-move") {
    return;
  }
  const snapped = snapWorld(world.x, world.z);
  if (!state.drag.undoCaptured) {
    captureUndoSnapshot();
    state.drag.undoCaptured = true;
  }
  const target = state.drag.target;
  if (target.layer === "spawn") {
    state.track.spawn.x = snapped.x;
    state.track.spawn.z = snapped.z;
  } else if (target.layer === "goal") {
    state.track.goal.x = snapped.x;
    state.track.goal.z = snapped.z;
  } else if (target.layer === "spawn_set") {
    const item = state.track.spawn_set[target.index];
    if (item) {
      item.x = snapped.x;
      item.z = snapped.z;
    }
  } else if (target.layer === "checkpoints") {
    const item = state.track.checkpoints[target.index];
    if (item) {
      item.x = snapped.x;
      item.z = snapped.z;
    }
  } else if (target.layer === "centerline") {
    const item = state.track.centerline[target.index];
    if (item) {
      item[0] = snapped.x;
      item[1] = snapped.z;
    }
  }
  state.track = normalizeTrack(state.track);
  state.dirty = true;
  persistDraft();
  renderInspector();
  refreshCanvasStats();
  updateDocumentTitle();
  renderEditor();
}

function applyTileBrush(cell) {
  if (!state.track) {
    return;
  }
  if (cell.x < 0 || cell.z < 0 || cell.x >= state.track.width || cell.z >= state.track.height) {
    return;
  }
  if (state.track.tiles[cell.z][cell.x] === state.tileBrush) {
    return;
  }
  const key = `${cell.x}:${cell.z}`;
  if (state.drag && state.drag.kind === "tile-brush" && state.drag.lastCellKey === key) {
    return;
  }
  if (state.drag && state.drag.kind === "tile-brush" && !state.drag.undoCaptured) {
    captureUndoSnapshot();
    state.drag.undoCaptured = true;
  }
  const changed = setTrackTile(state.track, cell.x, cell.z, state.tileBrush);
  if (!changed) {
    return;
  }
  state.track = normalizeTrack(state.track);
  state.dirty = true;
  persistDraft();
  if (state.drag && state.drag.kind === "tile-brush") {
    state.drag.lastCellKey = key;
  }
  refreshCanvasStats();
  updateDocumentTitle();
  renderEditor();
}

function setTrackTile(track, cellX, cellZ, symbol) {
  if (cellX < 0 || cellZ < 0 || cellX >= track.width || cellZ >= track.height) {
    return false;
  }
  const row = track.tiles[cellZ];
  if (row[cellX] === symbol) {
    return false;
  }
  track.tiles[cellZ] = row.slice(0, cellX) + symbol + row.slice(cellX + 1);
  return true;
}

function worldToCell(worldX, worldZ) {
  return {
    x: Math.floor(worldX / state.track.tile_size),
    z: Math.floor(worldZ / state.track.tile_size),
  };
}

function snapWorld(worldX, worldZ) {
  const cell = worldToCell(worldX, worldZ);
  return {
    x: (cell.x + 0.5) * state.track.tile_size,
    z: (cell.z + 0.5) * state.track.tile_size,
  };
}

function worldToScreen(worldX, worldZ) {
  return {
    x: state.view.offsetX + worldX * state.view.zoom,
    y: state.view.offsetY + worldZ * state.view.zoom,
  };
}

function screenToWorld(screenX, screenY) {
  return {
    x: screenToWorldX(screenX),
    z: screenToWorldZ(screenY),
  };
}

function screenToWorldX(screenX) {
  return (screenX - state.view.offsetX) / state.view.zoom;
}

function screenToWorldZ(screenY) {
  return (screenY - state.view.offsetY) / state.view.zoom;
}

function nearestSpawnSetIndex(screenX, screenY) {
  return nearestIndexedPoint(state.track.spawn_set.map((item) => [item.x, item.z]), screenX, screenY);
}

function nearestCheckpointIndex(screenX, screenY) {
  return nearestIndexedPoint(state.track.checkpoints.map((item) => [item.x, item.z]), screenX, screenY);
}

function nearestCenterlinePointIndex(screenX, screenY) {
  return nearestIndexedPoint(state.track.centerline, screenX, screenY);
}

function nearestIndexedPoint(points, screenX, screenY) {
  let bestIndex = -1;
  let bestDistance = Number.POSITIVE_INFINITY;
  points.forEach((point, index) => {
    const screen = worldToScreen(point[0], point[1]);
    const distance = Math.hypot(screen.x - screenX, screen.y - screenY);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  });
  return { index: bestIndex, distance: bestDistance };
}

function nearestCenterlineSegment(worldX, worldZ) {
  let bestIndex = -1;
  let bestDistance = Number.POSITIVE_INFINITY;
  for (let index = 0; index < state.track.centerline.length - 1; index += 1) {
    const a = state.track.centerline[index];
    const b = state.track.centerline[index + 1];
    const distance = distancePointToSegment(worldX, worldZ, a[0], a[1], b[0], b[1]);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestIndex = index;
    }
  }
  return { index: bestIndex, distance: bestDistance };
}

function distancePointToSegment(px, py, ax, ay, bx, by) {
  const abx = bx - ax;
  const aby = by - ay;
  const lengthSquared = abx * abx + aby * aby;
  if (lengthSquared <= 1.0e-9) {
    return Math.hypot(px - ax, py - ay);
  }
  const t = ((px - ax) * abx + (py - ay) * aby) / lengthSquared;
  const clamped = Math.max(0, Math.min(1, t));
  const sx = ax + abx * clamped;
  const sy = ay + aby * clamped;
  return Math.hypot(px - sx, py - sy);
}

function normalizedRect(a, b) {
  return {
    minX: Math.max(0, Math.min(a.x, b.x)),
    maxX: Math.min(state.track.width - 1, Math.max(a.x, b.x)),
    minZ: Math.max(0, Math.min(a.z, b.z)),
    maxZ: Math.min(state.track.height - 1, Math.max(a.z, b.z)),
  };
}

function pointerFromEvent(event) {
  const rect = dom.editorCanvas.getBoundingClientRect();
  return {
    x: event.clientX - rect.left,
    y: event.clientY - rect.top,
  };
}

function persistDraft() {
  if (state.track) {
    Common.saveDraftTrack(state.track, state.currentPath);
  }
  updateDraftButton();
}

function confirmDiscardDirty() {
  if (!state.dirty) {
    return true;
  }
  return window.confirm("要放弃当前未保存的赛道改动吗？");
}

function formatValidation(validation, prefix) {
  const lines = [];
  if (prefix) {
    lines.push(prefix);
  }
  const errors = validation && validation.errors ? validation.errors : [];
  const warnings = validation && validation.warnings ? validation.warnings : [];
  lines.push(`错误数=${errors.length}`);
  lines.push(`警告数=${warnings.length}`);
  for (const error of errors) {
    lines.push(`错误：${error}`);
  }
  for (const warning of warnings) {
    lines.push(`警告：${warning}`);
  }
  return lines.join("\n");
}

function buildTilePalette() {
  dom.tilePalette.innerHTML = "";
  for (const tile of TILE_TYPES) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tile-swatch";
    button.dataset.symbol = tile.symbol;
    button.style.background = `linear-gradient(180deg, ${tile.color}, ${tile.border})`;
    button.innerHTML = `<span>${escapeHtml(tile.symbol)}</span><strong>${escapeHtml(tile.label)}</strong>`;
    button.addEventListener("click", () => {
      state.tileBrush = tile.symbol;
      updateTilePaletteSelection();
    });
    dom.tilePalette.appendChild(button);
  }
  updateTilePaletteSelection();
}

function updateTilePaletteSelection() {
  for (const element of dom.tilePalette.querySelectorAll(".tile-swatch")) {
    element.classList.toggle("is-active", element.dataset.symbol === state.tileBrush);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

init();
