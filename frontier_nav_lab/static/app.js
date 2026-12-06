"use strict";

const byId = id => document.getElementById(id);
const canvas = byId("world");
const ctx = canvas.getContext("2d");
const session = crypto.getRandomValues(new Uint32Array(4)).join("-");
const defaultCamera = { yaw: -0.46, pitch: Math.asin(0.62), zoom: 1, top: false };
const camera = { ...defaultCamera };
const pressed = new Set();
const driveKeys = new Set(["w", "a", "s", "d", "arrowup", "arrowdown", "arrowleft", "arrowright"]);
const mapLabels = {
  apartment: "Furnished apartment",
  room: "Open room", doorway: "Doorway", "u-trap": "U-shaped trap",
  warehouse: "Warehouse aisles", office: "Office suite", procedural: "Procedural floor plan",
  "test-procedural": "Larger procedural floor plan",
  maze: "Dead-end maze", moving: "Moving obstacle", "test-switchback": "Switchback",
  "test-maze": "Larger maze", "test-moving": "Switchback with moving obstacle",
};
// Local box coordinates are fractions of the fixture's collision footprint.
const furniture = {
  bed: [
    [0,0,1,1,0,0.29,"#896d5b","#584339"],
    [0.05,0.06,0.92,0.94,0.29,0.46,"#dbe6dd","#9bada3"],
    [0.06,0.06,0.64,0.94,0.46,0.50,"#648cb7","#48688b"],
    [0.69,0.14,0.90,0.46,0.46,0.56,"#f5efdf","#c2b9a6"],
    [0.69,0.54,0.90,0.86,0.46,0.56,"#f5efdf","#c2b9a6"],
    [0.93,0,1,1,0.21,0.89,"#9d7c65","#6b5344"],
  ],
  sofa: [
    [0,0,1,1,0,0.38,"#b47157","#784e40"],
    [0,0,1,0.21,0.38,0.92,"#d69073","#a35f48"],
    [0,0.20,0.10,1,0.38,0.65,"#cc876b","#a35f48"],
    [0.90,0.20,1,1,0.38,0.65,"#cc876b","#a35f48"],
    [0.11,0.24,0.495,0.96,0.38,0.49,"#e2a38a","#a35f48"],
    [0.505,0.24,0.89,0.96,0.38,0.49,"#e2a38a","#a35f48"],
  ],
  bookcase: [[0,0,1,1,0,1.43,"#ac8059","#78563d"],
    [0.70,0.08,0.99,0.31,1.43,1.47,"#7da8a0","#587771"],
    [0.70,0.35,0.99,0.54,1.43,1.47,"#e0ad72","#a8754d"]],
  counter: [[0,0,1,1,0,0.83,"#71988d","#496b63"],
    [0,0,1,1,0.83,0.92,"#d9d4bc","#a29b84"],
    [0.71,0.21,0.91,0.77,0.92,0.95,"#a3b4b8","#687b80"]],
  wardrobe: [[0,0,1,1,0,1.55,"#a38164","#6d5343"]],
  nightstand: [[0,0,1,1,0,0.48,"#b98d62","#785838"]],
  door: [[0,0,1,1,0,1.30,"#dcb279","#a17146"],
    [0.88,0.04,0.96,0.96,0.67,0.74,"#fae4a5","#c6a567"]],
};

function tableParts(height) {
  const legs = [[0,0], [0.88,0], [0,0.88], [0.88,0.88]].map(([x,y]) =>
    [x,y,x+0.12,y+0.12,0,height-0.09,"#8c6144","#61432e"]);
  return [...legs, [0,0,1,1,height-0.09,height,"#c49b70","#8c6144"]];
}
furniture["coffee table"] = tableParts(0.42);
furniture["dining table"] = tableParts(0.77);
let state, recording, drag;
let latestTraining;
let supportsContinuousTraining;
let trainingRequestPending = false;
let selectedRun = "";
let trainingStream;
let holdUntil = 0;
const trainingActive = run => ["starting", "training", "stopping"].includes(run?.status);
let replayIndex = 0;
let playing = false;
let pending = Promise.resolve();
let queued = 0;
let accumulated = 0;
let previousTime = 0;

async function request(path, data) {
  const response = await fetch(path, data === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...data, session }),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Simulator request failed.");
  return result;
}

function setPlaying(value) {
  playing = value;
  const training = byId("watchTraining").checked;
  const fastSpeeds = byId("trainingSpeeds");
  fastSpeeds.hidden = !training;
  fastSpeeds.disabled = !training;
  if (!training && Number(byId("speed").value) > 8) byId("speed").value = "8";
  accumulated = 0;
  byId("play").textContent = playing ? "Pause" : "Play";
  updateTelemetry();
}

function action(work) {
  queued += 1;
  pending = pending.then(async () => {
    byId("error").textContent = "";
    try {
      await work();
    } catch (error) {
      setPlaying(false);
      byId("error").textContent = error.message;
    } finally {
      queued -= 1;
    }
  });
  return pending;
}

function setOptions(select, options, first) {
  const current = select.value;
  select.replaceChildren(...(first ? [new Option(first, "")] : []),
    ...options.map(([label, value]) => new Option(label, value)));
  if ([...select.options].some(option => option.value === current)) select.value = current;
}

async function refresh() {
  const catalog = await request("/api/catalog");
  supportsContinuousTraining = catalog.continuousTraining === true;
  setOptions(byId("map"), catalog.maps.map(map =>
    [mapLabels[map] + (catalog.testMaps.includes(map) ? " (held out)" : ""), map]));
  setOptions(byId("checkpoint"), catalog.checkpoints.map(name => [name, name]), "Rule-based frontier");
  setOptions(byId("replay"), catalog.replays.map(name => [name, name]), "Live simulator");
}

async function reset() {
  byId("watchTraining").checked = false;
  trainingStream = null;
  setPlaying(false);
  const next = await request("/api/reset", {
    map: byId("map").value,
    seed: byId("seed").value,
    checkpoint: byId("checkpoint").value,
    obstacles: Number(byId("obstacles").value),
    robotSpeed: byId("robotSpeed").value || null,
    randomStart: byId("randomStart").checked,
    randomGoal: byId("randomGoal").checked,
  });
  recording = null;
  byId("replay").value = "";
  byId("seekLabel").hidden = true;
  show(next);
}

function show(next) {
  state = next;
  if (state.frame.outcome && !byId("watchTraining").checked) setPlaying(false);
  updateTelemetry();
  draw();
}

function showReplay(index) {
  replayIndex = Math.max(0, Math.min(recording.frames.length - 1, index));
  byId("seek").value = replayIndex;
  show({
    scene: recording.scene,
    frame: recording.frames[replayIndex],
    trajectory: recording.frames.slice(0, replayIndex + 1).flatMap((frame, i) =>
      i === 0 ? [frame.pose] : frame.travel ?? [frame.pose]),
  });
  if (replayIndex === recording.frames.length - 1) setPlaying(false);
}

async function selectReplay() {
  byId("watchTraining").checked = false;
  trainingStream = null;
  setPlaying(false);
  const file = byId("replay").value;
  if (!file) return reset();
  recording = await request("/api/replay?file=" + encodeURIComponent(file));
  byId("seek").max = recording.frames.length - 1;
  byId("seekLabel").hidden = false;
  showReplay(0);
}

function manualWheels() {
  if (!byId("manual").checked) return null;
  const down = (...keys) => Number(keys.some(key => pressed.has(key)));
  if (!pressed.size) return [Number(byId("left").value), Number(byId("right").value)];
  const forward = down("w", "arrowup") - down("s", "arrowdown");
  const turn = down("d", "arrowright") - down("a", "arrowleft");
  const clamp = value => Math.max(-1, Math.min(1, value));
  return [clamp(0.7 * forward - 0.4 * turn), clamp(0.7 * forward + 0.4 * turn)];
}

async function step(ticks) {
  if (byId("watchTraining").checked) return stepTraining();
  if (recording) {
    showReplay(replayIndex + ticks);
  } else if (state && !state.frame.outcome) {
    const next = await request("/api/tick", { ticks, wheels: manualWheels() });
    if (!byId("watchTraining").checked) show(next);
  }
}

function updateTelemetry() {
  if (!state) return;
  const { scene, frame } = state;
  const watching = byId("watchTraining").checked;
  const outcomes = { goal: "Goal reached", collision: "Collision", timeout: "Timed out" };
  byId("status").textContent = watching && latestTraining
    ? `Training monitor · ${latestTraining.status}`
    : outcomes[frame.outcome] || (playing ? "Running" : "Paused");
  const [x, y, angle] = frame.pose;
  const hud = byId("trainingHud");
  hud.hidden = !watching || state.episode == null;
  hud.dataset.collision = String(frame.outcome === "collision");
  if (!hud.hidden) {
    const event = outcomes[frame.outcome] || (frame.steps === 0 ? "Start" : "");
    hud.textContent = [
      `Episode ${state.episode} · tick ${frame.steps} · decision ${state.decision}`,
      event,
      state.tick_reward == null ? "" : `Reward ${state.tick_reward.toFixed(3)}`,
      `Return ${frame.reward.toFixed(2)}`,
      state.policy_value == null ? "" : `Decision value ${state.policy_value.toFixed(2)}`,
    ].filter(Boolean).join(" · ");
  }
  const rows = [
    ["Map", mapLabels[scene.map] + " · seed " + scene.layout_seed],
    ["Controller", (recording ? "Replay · " : "") +
      (scene.algorithm === "baseline" ? "Rule-based frontier" : scene.algorithm)],
    ["Robot", `(${x.toFixed(3)}, ${y.toFixed(3)}) m · ${(angle * 180 / Math.PI).toFixed(0)}°`],
    ["Goal", `(${scene.goal[0].toFixed(3)}, ${scene.goal[1].toFixed(3)}) m`],
    ["Steps", frame.steps],
    ["Return", frame.reward.toFixed(2)],
    ...(state.tick_reward == null ? [] : [["Tick reward", state.tick_reward.toFixed(3)]]),
    ...(state.policy_value == null ? [] : [["Value at decision start", state.policy_value.toFixed(3)]]),
    ...(frame.wheel_speeds ? [["Wheel speeds", frame.wheel_speeds.map(v => v.toFixed(2)).join(" / ") + " m/s"]] : []),
    ...(scene.max_speed ? [["Speed limit", scene.max_speed.toFixed(2) + " m/s"]] : []),
  ];
  byId("telemetry").replaceChildren(...rows.flatMap(([label, value]) => {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    return [term, detail];
  }));
}

function draw() {
  if (!state) return;
  const { scene, frame, trajectory } = state;
  const pixelRatio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const backingWidth = Math.round(width * pixelRatio), backingHeight = Math.round(height * pixelRatio);
  if (canvas.width !== backingWidth || canvas.height !== backingHeight) {
    canvas.width = backingWidth;
    canvas.height = backingHeight;
  }
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const yaw = camera.top ? 0 : camera.yaw;
  const pitch = camera.top ? Math.PI / 2 : camera.pitch;
  const tilt = Math.sin(pitch);
  const c = Math.cos(yaw), s = Math.sin(yaw);
  // Fit the map's diagonal once per viewport size so orbiting cannot change zoom.
  const diameter = Math.hypot(scene.width, scene.height);
  const scale = camera.zoom * Math.min(width * 0.87 / diameter, height * 0.76 / (diameter + 1));
  const vertical = Math.cos(pitch);
  const depth = (x, y) => s * (x - scene.width / 2) + c * (y - scene.height / 2);
  function project([x, y, z = 0]) {
    return [width / 2 + scale * (c * (x - scene.width / 2) - s * (y - scene.height / 2)),
      height / 2 + scale * (depth(x, y) * tilt - z * vertical)];
  }

  function paint(points, { fill, stroke, weight = 1, closed = false } = {}) {
    if (!points.length) return;
    ctx.beginPath();
    ctx.moveTo(...project(points[0]));
    for (const point of points.slice(1)) ctx.lineTo(...project(point));
    if (closed) ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = weight; ctx.stroke(); }
  }

  const square = (x, y) => [[x,y], [x+1,y], [x+1,y+1], [x,y+1]];
  function circle(x, y, radius, sides = 20) {
    return Array.from({ length: sides }, (_, i) => {
      const angle = 2 * Math.PI * i / sides;
      return [x + radius * Math.cos(angle), y + radius * Math.sin(angle)];
    });
  }

  paint([[0,0], [scene.width,0], [scene.width,scene.height], [0,scene.height]],
    { fill: byId("showWorld").checked ? "#514943" : "#263943", closed: true });
  if (byId("showWorld").checked && scene.map === "apartment") {
    paint([[8.32,0.18],[16.82,0.18],[16.82,6.85],[8.32,6.85]],
      { fill: "#565c5c", closed: true });
    paint([[0.55,0.75],[4.75,0.75],[4.75,4.95],[0.55,4.95]],
      { fill: "#67504c", stroke: "#866963", closed: true });
    paint([[11.88,7.63],[16.27,7.63],[16.27,10.36],[11.88,10.36]],
      { fill: "#5c596a", stroke: "#7a758d", closed: true });
  }
  if (!byId("showWorld").checked || byId("showGrid").checked) {
    for (const [x, y] of frame.free) paint(square(x, y), { fill: "#31574eaa", closed: true });
    for (const [x, y] of frame.blocked) paint(square(x, y), { fill: "#914a50b9", closed: true });
    for (let x = 0; x <= scene.width; x++) paint([[x,0], [x,scene.height]], { stroke: "#405964" });
    for (let y = 0; y <= scene.height; y++) paint([[0,y], [scene.width,y]], { stroke: "#405964" });
  }
  const [x, y, heading] = frame.pose;
  if (byId("showLidar").checked) {
    for (const end of frame.lidar) paint([[x,y,0.44], [...end,0.44]], { stroke: "#72dfd65e" });
  }
  if (byId("showTrail").checked) {
    paint(trajectory.map(point => point.slice(0, 2)), { stroke: "#a1a8ff", weight: 2 });
  }
  if (byId("showPlan").checked && frame.path.length) {
    paint([[x,y], ...frame.path], { stroke: "#ffd47c", weight: 2.5 });
  }
  paint(circle(...scene.goal, 0.39), { fill: "#244a39", stroke: "#98efae", weight: 2, closed: true });
  paint(circle(...scene.goal, 0.12), { fill: "#98efae", closed: true });

  const objects = [];
  function box(left, low, right, high, bottom, height, top, faces, edge = faces) {
    return { base: [[left,low], [right,low], [right,high], [left,high]],
      x: (left + right) / 2, y: (low + high) / 2, bottom, height, top, faces, edge };
  }
  if (byId("showWorld").checked) {
    // Older recorded episodes encode walls as unit squares and expose one obstacle.
    const rectangles = scene.wall_rectangles ??
      scene.walls.map(([wx, wy]) => [wx, wy, wx + 1, wy + 1]);
    for (const [left, low, right, high] of rectangles) {
      objects.push(box(left, low, right, high, 0, 0.88,
        "#acac9d", "#767a73", "#919187"));
    }
    for (const [kind, [left, low, right, high]] of scene.fixtures ?? []) {
      for (const [u0,v0,u1,v1,bottom,top,cap,side] of furniture[kind] ?? []) {
        objects.push(box(left + (right-left)*u0, low + (high-low)*v0,
          left + (right-left)*u1, low + (high-low)*v1, bottom, top, cap, side));
      }
    }
    for (const [ox, oy, radius] of frame.obstacles ?? (frame.obstacle ? [frame.obstacle] : [])) {
      objects.push({ base: circle(ox, oy, radius), x: ox, y: oy, height: 0.85,
        top: "#ef9e79", faces: "#a55848", edge: "#bb6d56" });
    }
  }
  const hc = Math.cos(heading), hs = Math.sin(heading);
  const local = ([u,v]) => [x + hc*u - hs*v, y + hs*u + hc*v];
  function robotPart(base, bottom, height, top, faces, edge = faces) {
    return { base: base.map(local), x, y, bottom, height, top, faces, edge };
  }
  for (const side of [-1, 1]) {
    const inner = side * 0.155, outer = side * 0.235;
    const low = Math.min(inner, outer), high = Math.max(inner, outer);
    objects.push(robotPart([[-0.13,low],[0.12,low],[0.12,high],[-0.13,high]],
      0.02, 0.18, "#4d555b", "#22292e"));
  }
  objects.push(robotPart(circle(0,0,0.218), 0.10, 0.28, "#6ab6bd", "#346671", "#87c8ca"));
  objects.push(robotPart([[0.08,-0.071],[0.212,-0.042],[0.212,0.042],[0.08,0.071]],
    0.28, 0.288, "#c2eee9", "#589d9d"));
  objects.push(robotPart(circle(-0.02,0,0.065), 0.28, 0.42, "#78888e", "#47545d"));
  objects.push(robotPart(circle(-0.02,0,0.085), 0.42, 0.47, "#b6c8cf", "#64767e"));
  objects.sort((a, b) => depth(a.x, a.y) - depth(b.x, b.y) || a.height - b.height);
  for (const object of objects) {
    const top = object.base.map(point => [...point, object.height]);
    for (let i = 0; i < top.length; i++) {
      const next = (i + 1) % top.length;
      const a = object.base[i], b = object.base[next];
      const outward = s * (b[1] - a[1]) - c * (b[0] - a[0]);
      if (outward > 0) paint([[...a, object.bottom ?? 0], [...b, object.bottom ?? 0], top[next], top[i]],
        { fill: object.faces, stroke: object.edge, closed: true });
    }
    paint(top, { fill: object.top, stroke: object.edge, closed: true });

  }
  if (frame.outcome === "collision") {
    paint(circle(x, y, 0.32).map(point => [...point, 0.48]),
      { stroke: "#ff786a", weight: 3, closed: true });
  }
}

function animate(time) {
  const speed = Number(byId("speed").value);
  if (trainingStream && byId("watchTraining").checked) fillTrainingBuffer(trainingStream, speed, time);
  if (playing && byId("watchTraining").checked) {
    if (time >= holdUntil) accumulated += Math.min(100, time - previousTime) * speed;
    if (time >= holdUntil && accumulated >= 100) {
      const ticks = Math.floor(accumulated / 100);
      stepTraining(ticks, speed <= 8);
      accumulated %= 100;
    }
    previousTime = time;
    requestAnimationFrame(animate);
    return;
  }
  if (playing && !queued) {
    accumulated += Math.min(200, time - previousTime) * Number(byId("speed").value);
    const ticks = Math.floor(accumulated / 100);
    if (ticks > 0) {
      accumulated -= ticks * 100;
      action(() => step(ticks));
    }
  }
  previousTime = time;
  requestAnimationFrame(animate);
}

function watchTraining() {
  byId("watchTraining").checked = true;
  recording = null;
  trainingStream = null;
  holdUntil = 0;
  byId("replay").value = "";
  byId("seekLabel").hidden = true;
  byId("trainingPlayback").hidden = false;
  byId("trainingPlayback").textContent = "Waiting for training frames.";
  setPlaying(true);
}

function stepTraining(ticks = 1, holdOutcomes = true) {
  const stream = trainingStream;
  if (!stream?.frames.length) {
    if (stream?.ended) {
      setPlaying(false);
      byId("trainingPlayback").textContent = "All recorded ticks played.";
    }
    return;
  }
  const limit = Math.min(ticks, stream.frames.length);
  let event;
  let consumed = 0;
  while (consumed < limit) {
    event = stream.frames[consumed++];
    if (event.scene) {
      stream.scene = event.scene;
      stream.trajectory = [event.frame.pose.slice(0, 2)];
    } else {
      stream.trajectory.push(...(event.frame.travel ?? [event.frame.pose.slice(0, 2)]));
    }
    if (holdOutcomes && event.frame.outcome) {
      holdUntil = performance.now() + 700;
      break;
    }
  }
  stream.frames.splice(0, consumed);
  show({ ...event, scene: stream.scene, trajectory: stream.trajectory });
  byId("trainingPlayback").textContent = `Showing episode ${event.episode}, physics tick ${event.frame.steps}.`;
}

async function fillTrainingBuffer(stream, speed, time) {
  // Buffer about a quarter second at the selected speed, with room for one more request.
  const limit = Math.max(32, Math.ceil(speed * 2.5));
  if (stream.loading || stream.ended || stream.frames.length >= limit || time < stream.retryAt) return;
  stream.loading = true;
  const wasActive = trainingActive(latestTraining);
  try {
    const batch = await request(`/api/training-frames?run=${encodeURIComponent(stream.run)}&offset=${stream.offset}&limit=${limit}`);
    if (trainingStream !== stream) return;
    stream.frames.push(...batch.frames);
    stream.offset = batch.offset;
    if (!batch.frames.length) {
      stream.retryAt = performance.now() + 150;
      stream.ended = !wasActive;
    }
  } catch (error) {
    if (trainingStream === stream) byId("trainingPlayback").textContent = error.message;
    stream.retryAt = performance.now() + 1000;
  } finally {
    stream.loading = false;
  }
}

async function pollTraining() {
  try {
    const selection = selectedRun;
    const run = await request("/api/training?run=" + encodeURIComponent(selection));
    if (selection !== selectedRun || trainingRequestPending) return;
    const wasActive = trainingActive(latestTraining);
    latestTraining = run;
    byId("startTraining").disabled = Boolean(run?.managed && trainingActive(run));
    byId("stopTraining").disabled = !(run?.managed && ["starting", "training"].includes(run.status));
    byId("stopTraining").textContent = run?.status === "stopping" ? "Saving…" : "Stop and save";
    const bar = byId("trainingBar");
    if (!run) {
      byId("trainingProgress").textContent = "No training runs found.";
      bar.hidden = true;
      return;
    }
    const {goal, collision, timeout} = run.outcomes;
    const limit = run.budget == null ? "" : ` / ${run.budget.toLocaleString()}`;
    const status = run.status === "stopped" ? "Training stopped. Checkpoint saved" : run.status;
    byId("trainingProgress").textContent =
      `${status} · ${run.decisions.toLocaleString()}${limit} decisions · ${goal + collision + timeout} completed episodes. ` +
      `Goals ${goal} · collisions ${collision} · timeouts ${timeout}.`;
    bar.hidden = run.budget == null;
    if (!bar.hidden) {
      bar.max = run.budget;
      bar.value = run.decisions;
    }
    if (wasActive && ["finished", "stopped"].includes(run.status)) await refresh();
    if (!byId("watchTraining").checked) return;
    if (wasActive && run.status === "stopped") {
      setPlaying(false);
      byId("trainingPlayback").textContent = "Training stopped. Press Play to review the recorded ticks.";
    }
    if (!run.trace) {
      if (run.frame && run.scene) {
        setPlaying(false);
        show(run);
        byId("trainingPlayback").textContent = "Periodic snapshot. Start a viewer run for tick playback.";
      } else {
        byId("trainingPlayback").textContent = run.status === "failed"
          ? "Training failed before recording any frames." : "Waiting for training frames.";
      }
      return;
    }
    if (trainingStream?.run !== run.run) {
      trainingStream = { run: run.run, offset: 0, frames: [], ended: false, loading: false, retryAt: 0 };
    }
  } catch (error) {
    if (!trainingRequestPending) byId("trainingProgress").textContent = error.message;
  } finally {
    byId("trainingPlayback").hidden = !byId("watchTraining").checked;
    setTimeout(pollTraining, 250);
  }
}

byId("speed").addEventListener("change", () => {
  accumulated = 0;
  if (Number(byId("speed").value) > 8) holdUntil = 0;
});

function updateTrainingFields() {
  const sac = byId("trainAlgorithm").value === "sac";
  for (const [id, hidden] of [["ppoSettings", sac], ["sacSettings", !sac]]) {
    byId(id).hidden = hidden;
    byId(id).disabled = hidden;
  }
}

function validateTrainingForm() {
  const form = byId("trainingForm");
  const rate = form.elements.learningRate;
  rate.setCustomValidity(rate.valueAsNumber === 0 ? "Enter a learning rate greater than zero." : "");
  const ppo = byId("ppoSettings");
  const batch = ppo.querySelector('[name="batchSize"]');
  const rollout = form.elements.rolloutSteps;
  batch.setCustomValidity(!ppo.disabled && batch.valueAsNumber > rollout.valueAsNumber
    ? "Batch size must fit in the rollout." : "");
  if (form.checkValidity()) return true;
  const dialog = byId("trainingSettings");
  if (!dialog.open) dialog.showModal();
  form.reportValidity();
  return false;
}

byId("openTrainingSettings").addEventListener("click", () => byId("trainingSettings").showModal());
byId("trainAlgorithm").addEventListener("change", updateTrainingFields);
byId("trainingForm").addEventListener("input", () => {
  byId("trainingForm").elements.learningRate.setCustomValidity("");
  byId("ppoSettings").querySelector('[name="batchSize"]').setCustomValidity("");
});
byId("trainingForm").addEventListener("submit", event => {
  if (!validateTrainingForm()) event.preventDefault();
});
updateTrainingFields();

function showTrainingError(message) {
  const element = byId("trainingError");
  element.textContent = message;
  element.hidden = !message;
}

byId("startTraining").addEventListener("click", async () => {
  if (trainingRequestPending) return;
  showTrainingError("");
  if (!validateTrainingForm()) {
    showTrainingError("Correct the highlighted training setting and try again.");
    return;
  }
  for (const id of ["seed", "obstacles", "robotSpeed"]) {
    const field = byId(id);
    if (!field.reportValidity()) {
      showTrainingError(`${field.labels[0].textContent.trim()}: ${field.validationMessage}`);
      return;
    }
  }
  trainingRequestPending = true;
  const start = byId("startTraining");
  start.disabled = true;
  start.textContent = "Starting…";
  try {
    if (supportsContinuousTraining === undefined) await refresh();
    if (!supportsContinuousTraining) {
      throw new Error("This viewer server is running an older version. Restart the Python viewer, then refresh this page.");
    }
    const settings = Object.fromEntries([...new FormData(byId("trainingForm"))]
      .map(([key, value]) => [key, Number(value)]));
    const run = await request("/api/start-training", {
      ...settings,
      algorithm: byId("trainAlgorithm").value,
      map: byId("map").value,
      seed: Number(byId("seed").value),
      steps: byId("trainSteps").value ? byId("trainSteps").valueAsNumber : null,
      obstacles: Number(byId("obstacles").value),
      robotSpeed: byId("robotSpeed").value ? Number(byId("robotSpeed").value) : null,
      randomStart: byId("randomStart").checked,
      randomGoal: byId("randomGoal").checked,
    });
    selectedRun = run.run;
    latestTraining = { ...run, status: "starting" };
    byId("stopTraining").disabled = false;
    byId("trainingProgress").textContent = "Starting training…";
    watchTraining();
  } catch (error) {
    start.disabled = false;
    showTrainingError(error.message);
  } finally {
    trainingRequestPending = false;
    start.textContent = "Start training";
  }
});
byId("stopTraining").addEventListener("click", async () => {
  if (trainingRequestPending) return;
  const run = latestTraining;
  selectedRun = run.run;
  showTrainingError("");
  trainingRequestPending = true;
  byId("stopTraining").disabled = true;
  byId("stopTraining").textContent = "Saving…";
  if (byId("watchTraining").checked) setPlaying(false);
  byId("trainingProgress").textContent = "Stopping and saving the checkpoint…";
  try {
    await request("/api/stop-training", {run: run.run});
    latestTraining = { ...run, status: "stopping" };
  } catch (error) {
    showTrainingError(error.message);
  } finally {
    trainingRequestPending = false;
  }
});
byId("watchTraining").addEventListener("change", () => {
  if (byId("watchTraining").checked) watchTraining();
  else action(reset);
});
byId("checkpoint").addEventListener("change", () => action(reset));
byId("robotSpeed").addEventListener("change", () => {
  action(reset);
});
byId("map").addEventListener("change", () => {
  byId("obstacles").value = Number(byId("map").value.endsWith("moving"));
  action(reset);
});
byId("generate").addEventListener("click", () => {
  byId("map").value = "procedural";
  byId("seed").value = crypto.getRandomValues(new Uint32Array(1))[0];
  action(reset);
});
byId("obstacles").addEventListener("change", () => {
  action(reset);
});
for (const [id, direction] of [["nudgeForward", 1], ["nudgeBack", -1]]) {
  byId(id).addEventListener("click", () => {
    setPlaying(false);
    action(async () => {
      if (!byId("watchTraining").checked && !recording && state && !state.frame.outcome) {
        show(await request("/api/tick", {nudge: direction}));
      }
    });
  });
}
byId("reset").addEventListener("click", () => action(reset));
byId("refresh").addEventListener("click", () => action(refresh));
byId("replay").addEventListener("change", () => action(selectReplay));
byId("seek").addEventListener("input", event => { if (recording) { setPlaying(false); showReplay(+event.target.value); } });
byId("play").addEventListener("click", () => action(async () => {
  if (byId("watchTraining").checked) {
    if (!playing && trainingStream?.ended && !trainingStream.frames.length) watchTraining();
    else setPlaying(!playing);
    return;
  }
  if (!state) return;
  if (!playing && state.frame.outcome) {
    if (recording) showReplay(0);
    else await reset();
  }
  setPlaying(!playing);
}));
byId("step").addEventListener("click", () => { setPlaying(false); action(() => step(1)); });
byId("manual").addEventListener("change", event => { byId("drive").hidden = !event.target.checked; });
function toggleTop(value) {
  camera.top = value;
  byId("top").setAttribute("aria-pressed", String(value));
  draw();
}
byId("top").addEventListener("click", () => toggleTop(!camera.top));
function zoom(factor) {
  camera.zoom = Math.max(0.45, Math.min(3.2, camera.zoom * factor));
  draw();
}
byId("zoomIn").addEventListener("click", () => zoom(1.2));
byId("zoomOut").addEventListener("click", () => zoom(1 / 1.2));
byId("resetView").addEventListener("click", () => {
  Object.assign(camera, defaultCamera);
  toggleTop(false);
});
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
  const delta = Math.max(-180, Math.min(180, event.deltaY * unit));
  zoom(Math.exp(-delta * 0.0015));
}, { passive: false });
canvas.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0 || drag) return;
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY, active: false };
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", event => {
  if (!drag || drag.id !== event.pointerId) return;
  const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
  if (!drag.active && Math.hypot(dx, dy) < 3) return;
  drag.active = true;
  drag.x = event.clientX;
  drag.y = event.clientY;
  camera.yaw -= dx * 0.007;
  camera.pitch = Math.max(0.24, Math.min(1.4, camera.pitch + dy * 0.006));
  if (camera.top) toggleTop(false);
  else draw();
});
canvas.addEventListener("lostpointercapture", event => {
  if (drag?.id === event.pointerId) drag = null;
});
for (const id of ["showGrid", "showLidar", "showTrail", "showPlan", "showWorld"]) byId(id).addEventListener("change", draw);
window.addEventListener("keydown", event => {
  const key = event.key.toLowerCase();
  if (!byId("manual").checked || !driveKeys.has(key) || event.target.matches("input, select, button")) return;
  event.preventDefault();
  pressed.add(key);
});
window.addEventListener("keyup", event => pressed.delete(event.key.toLowerCase()));
window.addEventListener("blur", () => pressed.clear());
new ResizeObserver(draw).observe(canvas);
action(async () => {
  await refresh();
  byId("map").value = "apartment";
  await reset();
});
requestAnimationFrame(animate);

pollTraining();
