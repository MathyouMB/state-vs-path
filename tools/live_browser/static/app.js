// Live browser: replay a prepared match as if it were live, and retrieve the current
// possession's precedents under each distance as it unfolds (P4-c).
//
// Playback: a match overview as JSON and the tracking in float32
// chunks of CHUNK frames (per frame the ball, the home slots, then the away slots, each
// (x, y) in metres from the centre spot, y up; NaN = not tracked), frames addressed by
// row index within a period.
//
// Search: while the playhead is inside a possession, the page asks /live for the query
// there (the possession from its first frame to the playhead, at most 5 s) and every
// distance's precedents and forecasts. One request is in flight at a time; while playing,
// at most one every SEARCH_EVERY_MS. The answer only changes when the query does (a new
// possession, or a longer prefix), so a paused or finished possession is not re-asked.
"use strict";

const CHUNK = 750; // 30 s at 25 Hz
const PREFETCH = 2;
const KEEP = 12;
const PITCH = { length: 105, width: 68 };
const TRAIL_FRAMES = 50; // 2 s of ball trail
const FLASH_FRAMES = 40; // how long an event label stays up on the pitch
const LEAD_IN_FRAMES = 25; // jumping to an event starts 1 s before it
const TURNOVERS = new Set(["BALL LOST", "BALL OUT", "RECOVERY"]);
const SEARCH_EVERY_MS = 140;
const MIN_FRAMES = 25; // the server searches once 1 s of a possession is seen
const METHOD_LABELS = { ball: "Ball", multi_agent: "Multi-agent", interaction: "Interaction", end_state: "End state" };
// Distances that compare one moment, each situation's state after as many frames as the
// query has, instead of the path to it (D32)
const STATE_METHODS = new Set(["end_state"]);
const MOMENT_HOLD_FRAMES = 38; // the preview pauses 1.5 s at the moment a state distance compared
const END_HOLD_FRAMES = 25; // and 1 s on its last frame before looping
const TARGET_LABELS = { next_action: "Next action", possession_end: "Possession end", final_third: "Reaches the final third" };

const $ = (id) => document.getElementById(id);
const COLOR_TOKENS = ["--home", "--away", "--ball", "--pitch", "--pitch-line", "--text", "--muted", "--faint", "--accent"];
let colors = {};
function readColors() {
  const style = getComputedStyle(document.documentElement);
  colors = Object.fromEntries(COLOR_TOKENS.map((name) => [name, style.getPropertyValue(name).trim()]));
}
const css = (name) => colors[name];

const state = {
  matches: [],
  overview: null,
  key: null, // "dataset/match_id"
  period: null,
  pos: 0,
  playing: false,
  speed: 1,
  chunks: new Map(),
  generation: 0,
  periodPossessions: [], // overview possessions of this period, with corpus info merged in
  periodEvents: [], // overview events of this period, in order
  situations: [], // /situations for the whole match
  back: null, // where "Back" returns to after opening a precedent
  lastListed: -1,
  lastEvent: -1,
  list: "possessions", // what the left panel lists: "possessions" | "events"
};

const live = {
  status: null, // /api/status
  inflight: false,
  lastKey: null,
  lastAt: 0,
  answer: null, // the last /live answer
  local: null, // a query state worked out on the page (no possession / waiting)
  method: null, // the distance whose precedents are listed
  selected: null, // the previewed precedent (its key)
  preview: null, // /api/situations answer
  previewStart: 0,
  previewMoment: null, // the frame a state distance compared the preview at (null: its path was)
};

// --- helpers ------------------------------------------------------------------------

function clock(row) {
  const seconds = Math.max(0, row) / 25;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function lastStartingBy(items, row) {
  let lo = 0;
  let hi = items.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid].start <= row) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
}

async function getJSON(url) {
  const response = await fetch(url);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(body.error || `${response.status} ${response.statusText}`);
    error.status = response.status;
    throw error;
  }
  return body;
}

function matchUrl(dataset, matchId) {
  return `/api/matches/${encodeURIComponent(dataset)}/${encodeURIComponent(matchId)}`;
}

function setStatus(text) {
  $("status").textContent = text;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const pretty = (value) => String(value).replaceAll("_", " ");

// --- tracking chunks ----------------------------------------------------------------

function slots(period) {
  return 1 + period.n_home + period.n_away;
}

function requestChunk(index) {
  const period = state.period;
  if (index < 0 || index * CHUNK >= period.n_frames) return;
  const key = `${period.period}:${index}`;
  if (state.chunks.has(key)) return;
  const generation = state.generation;
  const [dataset, matchId] = state.key.split("/");
  const url = `${matchUrl(dataset, matchId)}/tracking?period=${period.period}&start=${index * CHUNK}&count=${CHUNK}`;
  const promise = fetch(url)
    .then((r) => {
      if (!r.ok) throw new Error(`tracking: ${r.status}`);
      return r.arrayBuffer();
    })
    .then((buffer) => {
      if (generation !== state.generation) return;
      state.chunks.set(key, new Float32Array(buffer));
      evictChunks(index);
    })
    .catch((err) => {
      if (generation !== state.generation) return;
      state.chunks.delete(key);
      setStatus(`Could not load tracking: ${err.message}`);
    });
  state.chunks.set(key, promise);
}

function evictChunks(around) {
  if (state.chunks.size <= KEEP) return;
  const p = state.period.period;
  const far = [...state.chunks.keys()]
    .map((key) => key.split(":").map(Number))
    .filter(([period, index]) => period !== p || Math.abs(index - around) > KEEP / 2);
  for (const [period, index] of far) state.chunks.delete(`${period}:${index}`);
}

function frameAt(row) {
  const period = state.period;
  if (row < 0 || row >= period.n_frames) return null;
  const chunk = state.chunks.get(`${period.period}:${Math.floor(row / CHUNK)}`);
  if (!(chunk instanceof Float32Array)) return null;
  const width = slots(period) * 2;
  const offset = (row % CHUNK) * width;
  if (offset + width > chunk.length) return null;
  return chunk.subarray(offset, offset + width);
}

function ensureChunks() {
  const index = Math.floor(state.pos / CHUNK);
  for (let i = 0; i <= PREFETCH; i++) requestChunk(index + i);
  // the query path reaches 5 s back, the trail 2 s
  if (state.pos % CHUNK < 125) requestChunk(index - 1);
}

// --- drawing a pitch (the main one and the preview) ------------------------------------

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  canvas.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
  return rect;
}

function makeView(canvas, margin) {
  const rect = resizeCanvas(canvas);
  const scale = Math.min(rect.width / (PITCH.length + 2 * margin), rect.height / (PITCH.width + 2 * margin));
  return { scale, cx: rect.width / 2, cy: rect.height / 2, width: rect.width, height: rect.height };
}

const px = (v, x) => v.cx + x * v.scale;
const py = (v, y) => v.cy - y * v.scale;

function drawPitch(ctx, v) {
  const { scale } = v;
  const L = PITCH.length / 2;
  const W = PITCH.width / 2;
  ctx.fillStyle = css("--pitch");
  const grass = 4 * scale;
  ctx.beginPath();
  ctx.roundRect(px(v, -L) - grass, py(v, W) - grass, PITCH.length * scale + 2 * grass, PITCH.width * scale + 2 * grass, 10);
  ctx.fill();

  ctx.fillStyle = "rgba(255,255,255,0.035)";
  for (let i = 0; i < 12; i += 2) {
    ctx.fillRect(px(v, -L + (i * PITCH.length) / 12), py(v, W), (PITCH.length / 12) * scale, PITCH.width * scale);
  }

  ctx.strokeStyle = css("--pitch-line");
  ctx.lineWidth = Math.max(1, 0.12 * scale);
  const rect = (x0, y0, x1, y1) => ctx.strokeRect(px(v, x0), py(v, y1), (x1 - x0) * scale, (y1 - y0) * scale);
  rect(-L, -W, L, W);
  ctx.beginPath();
  ctx.moveTo(px(v, 0), py(v, W));
  ctx.lineTo(px(v, 0), py(v, -W));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(px(v, 0), py(v, 0), 9.15 * scale, 0, 2 * Math.PI);
  ctx.stroke();

  for (const side of [-1, 1]) {
    const goalLine = side * L;
    const box = (depth, half) =>
      rect(Math.min(goalLine, goalLine - side * depth), -half, Math.max(goalLine, goalLine - side * depth), half);
    box(16.5, 20.16);
    box(5.5, 9.16);
    const spot = goalLine - side * 11;
    const angle = Math.acos(5.5 / 9.15);
    ctx.beginPath();
    if (side > 0) ctx.arc(px(v, spot), py(v, 0), 9.15 * scale, Math.PI - angle, Math.PI + angle);
    else ctx.arc(px(v, spot), py(v, 0), 9.15 * scale, -angle, angle);
    ctx.stroke();
    ctx.strokeRect(px(v, side > 0 ? goalLine : goalLine - 2), py(v, 3.66), 2 * scale, 7.32 * scale);
  }

  ctx.fillStyle = css("--pitch-line");
  for (const x of [-L + 11, 0, L - 11]) {
    ctx.beginPath();
    ctx.arc(px(v, x), py(v, 0), Math.max(1.5, 0.25 * scale), 0, 2 * Math.PI);
    ctx.fill();
  }
}

// players and the ball from a position getter at(i) -> [x, y] (NaN = not tracked)
function drawPlayers(ctx, v, at, nHome, nSlots, radius) {
  const teams = [
    [1, 1 + nHome, css("--home")],
    [1 + nHome, nSlots, css("--away")],
  ];
  for (const [from, to, color] of teams) {
    ctx.fillStyle = color;
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 1.2;
    for (let i = from; i < to; i++) {
      const [x, y] = at(i);
      if (x === null || y === null || Number.isNaN(x) || Number.isNaN(y)) continue;
      ctx.beginPath();
      ctx.arc(px(v, x), py(v, y), radius, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  }
  const [bx, by] = at(0);
  if (bx !== null && by !== null && !Number.isNaN(bx) && !Number.isNaN(by)) {
    ctx.fillStyle = css("--ball");
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px(v, bx), py(v, by), Math.max(2.5, 0.55 * v.scale), 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

function strokePath(ctx, v, points, color, width, dash) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(dash);
  ctx.beginPath();
  let pen = false;
  for (const [x, y] of points) {
    if (x === null || y === null || Number.isNaN(x) || Number.isNaN(y)) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(px(v, x), py(v, y));
    else ctx.moveTo(px(v, x), py(v, y));
    pen = true;
  }
  ctx.stroke();
  ctx.restore();
}

const lerp = (a, b, t) => (Number.isNaN(b) ? a : Number.isNaN(a) ? NaN : a + (b - a) * t);

// --- the main pitch ------------------------------------------------------------------

const pitchCanvas = $("pitch");
const pitchCtx = pitchCanvas.getContext("2d");
let view = { scale: 1, cx: 0, cy: 0, width: 1, height: 1 };

function currentPossession(row) {
  const p = state.periodPossessions[lastStartingBy(state.periodPossessions, row)];
  return p && row <= p.end ? p : null;
}

function drawFrame() {
  const ctx = pitchCtx;
  ctx.clearRect(0, 0, view.width, view.height);
  drawPitch(ctx, view);
  if (!state.period) return;

  const row = Math.floor(state.pos);
  const t = state.pos - row;
  const a = frameAt(row);
  if (!a) {
    setStatus("Loading tracking…");
    return;
  }
  if ($("status").textContent === "Loading tracking…") setStatus("");
  const b = frameAt(row + 1) || a;
  const at = (i) => [lerp(a[2 * i], b[2 * i], t), lerp(a[2 * i + 1], b[2 * i + 1], t)];

  // the query: the ball's path since the possession started (at most its first 5 s)
  const p = currentPossession(row);
  if ($("trail").checked && p) {
    const last = Math.min(row, p.start + 124);
    const points = [];
    for (let r = p.start; r <= last; r++) {
      const f = frameAt(r);
      points.push(f ? [f[0], f[1]] : [NaN, NaN]);
    }
    strokePath(ctx, view, points, css("--accent"), Math.max(2, 0.3 * view.scale), [6, 5]);
  }
  if ($("ball-trail").checked) drawTrail(ctx, row);
  drawPlayers(ctx, view, at, state.period.n_home, slots(state.period), Math.max(4, 0.9 * view.scale));
}

function drawTrail(ctx, row) {
  ctx.lineWidth = Math.max(1.5, 0.25 * view.scale);
  ctx.lineCap = "round";
  let prev = null;
  for (let r = Math.max(0, row - TRAIL_FRAMES); r <= row; r++) {
    const f = frameAt(r);
    const point = f && !Number.isNaN(f[0]) ? [px(view, f[0]), py(view, f[1])] : null;
    if (point && prev) {
      const age = (row - r) / TRAIL_FRAMES;
      ctx.strokeStyle = `rgba(255,255,255,${0.7 * (1 - age)})`;
      ctx.beginPath();
      ctx.moveTo(prev[0], prev[1]);
      ctx.lineTo(point[0], point[1]);
      ctx.stroke();
    }
    prev = point;
  }
}

// --- the timeline -------------------------------------------------------------------

const timeline = $("timeline");
const timelineCtx = timeline.getContext("2d");
let timelineRect = { width: 1, height: 1 };

function drawTimeline() {
  const ctx = timelineCtx;
  const { width, height } = timelineRect;
  ctx.clearRect(0, 0, width, height);
  if (!state.period) return;
  const n = state.period.n_frames;
  const x = (row) => (row / n) * width;

  const bandTop = 8;
  const bandHeight = (height - 22) / 2;
  for (const p of state.periodPossessions) {
    const home = p.team === "Home";
    ctx.fillStyle = home ? css("--home") : css("--away");
    ctx.globalAlpha = p.in_corpus === false ? 0.3 : 0.75; // possessions searched in the corpus stand out
    ctx.beginPath();
    ctx.roundRect(x(p.start), home ? bandTop : bandTop + bandHeight + 2, Math.max(1, x(p.end + 1) - x(p.start)), bandHeight - 2, 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  // the query window: the current possession's first 5 s, as far as the playhead
  const row = Math.floor(state.pos);
  const p = currentPossession(row);
  if (p) {
    const stop = Math.min(row, p.start + 124);
    ctx.strokeStyle = css("--accent");
    ctx.lineWidth = 2;
    ctx.strokeRect(x(p.start), 2, Math.max(2, x(stop + 1) - x(p.start)), height - 4);
  }

  // shots and set pieces as ticks below the bands
  for (const e of state.periodEvents) {
    if (e.type !== "SHOT" && e.type !== "SET PIECE") continue;
    ctx.fillStyle = e.type === "SHOT" ? css("--text") : css("--muted");
    const tall = e.type === "SHOT" ? 10 : 5;
    ctx.fillRect(Math.round(x(e.start)), height - 2 - tall, e.type === "SHOT" ? 2 : 1, tall);
  }

  ctx.fillStyle = css("--muted");
  ctx.font = "10px system-ui, sans-serif";
  const perMinute = 60 * 25;
  for (let m = 15; m * perMinute < n; m += 15) {
    ctx.fillRect(x(m * perMinute), 0, 1, 5);
    ctx.fillText(`${m}'`, x(m * perMinute) + 3, 7);
  }

  ctx.fillStyle = css("--accent");
  ctx.fillRect(Math.round(x(state.pos)) - 1, 0, 2, height);
}

function seekFromPointer(event) {
  if (!state.period) return;
  const rect = timeline.getBoundingClientRect();
  const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  seek(fraction * (state.period.n_frames - 1));
}

timeline.addEventListener("pointerdown", (event) => {
  timeline.setPointerCapture(event.pointerId);
  seekFromPointer(event);
});
timeline.addEventListener("pointermove", (event) => {
  if (timeline.hasPointerCapture(event.pointerId)) seekFromPointer(event);
});

// --- possessions list (left) -----------------------------------------------------------

function renderPossessionList() {
  const list = $("possession-list");
  list.replaceChildren();
  const onlyCorpus = $("possession-filter").value === "corpus";
  let shown = 0;
  state.periodPossessions.forEach((p, index) => {
    if (onlyCorpus && p.in_corpus !== true) return;
    shown += 1;
    const li = el("li", p.team === "Home" ? "home" : "away");
    li.dataset.index = index;
    if (p.in_corpus === false) li.classList.add("out");
    li.title =
      `${p.team} · ${p.start_reason.toLowerCase()} → ${pretty(p.end_reason.toLowerCase())}` +
      (p.in_corpus === false ? " · not in the corpus (too short or incomplete)" : "");
    li.append(
      el("time", "", clock(p.start)),
      el("span", "", `${p.team} · ${pretty(p.end_reason.toLowerCase())}`),
      el("span", "len", `${((p.end - p.start + 1) / 25).toFixed(1)} s`),
    );
    // jump to the end of its 5 s situation (or its end, if shorter), paused
    li.addEventListener("click", () => {
      setPlaying(false);
      seek(Math.min(p.end, p.start + 124));
    });
    list.append(li);
  });
  $("possession-count").textContent = shown;
  state.lastListed = -1;
}

function updateCurrentPossession(row) {
  const index = lastStartingBy(state.periodPossessions, row);
  if (index === state.lastListed) return;
  state.lastListed = index;
  const list = $("possession-list");
  list.querySelector("li.current")?.classList.remove("current");
  const item = list.querySelector(`li[data-index="${index}"]`);
  if (item) {
    item.classList.add("current");
    item.scrollIntoView({ block: "nearest" });
  }
}

function mergeSituations() {
  if (!state.overview) return;
  const p = state.period?.period;
  const byStart = new Map(state.situations.filter((s) => s.period === p).map((s) => [s.start, s]));
  state.periodPossessions = state.overview.possessions
    .filter((e) => e.period === p)
    .sort((a, b) => a.start - b.start)
    .map((e) => ({ ...e, ...(byStart.get(e.start) || {}) }));
}

async function loadSituations() {
  if (!state.key) return;
  const [dataset, matchId] = state.key.split("/");
  const generation = state.generation;
  try {
    const situations = await getJSON(`${matchUrl(dataset, matchId)}/situations`);
    if (generation !== state.generation) return;
    state.situations = situations;
    mergeSituations();
    renderPossessionList();
  } catch {
    // the list still works without corpus marks
  }
}

// --- readouts --------------------------------------------------------------------------

function updateReadouts() {
  const row = Math.floor(state.pos);
  $("clock").textContent = clock(row);
  $("frame-no").textContent = `P${state.period.period} · row ${row} / ${state.period.n_frames - 1}`;
  const p = currentPossession(row);
  const box = $("possession");
  box.replaceChildren();
  if (p) {
    const team = el("b", p.team === "Home" ? "home" : "away", p.team);
    box.append(team, ` in possession · ${p.start_reason.toLowerCase()} → ${pretty(p.end_reason.toLowerCase())}`);
  } else {
    box.textContent = "no possession";
  }
  updateCurrentPossession(row);
  updateCurrentEvent(row);
  updateEventFlash(row);
}

// --- the search loop ----------------------------------------------------------------------

// What the query at this row is, worked out on the page: a key that changes exactly when
// the server's answer would, or a local state that needs no request.
function queryState(row) {
  const p = currentPossession(row);
  if (!p) return { key: `none:${state.period.period}:${lastStartingBy(state.periodPossessions, row)}`, local: { reason: "No possession: the ball is dead or between teams." } };
  const frames = Math.min(row - p.start + 1, 125);
  if (frames < MIN_FRAMES) {
    return { key: `wait:${p.start}:${frames}`, local: { reason: `Waiting for 1 s of the possession (${(frames / 25).toFixed(1)} s so far).`, possession: p, frames } };
  }
  return { key: `${state.period.period}:${p.start}:${frames}:${$("k").value}`, local: null };
}

function maybeSearch(now) {
  if (!state.period) return;
  const row = Math.floor(state.pos);
  const { key, local } = queryState(row);
  if (key === live.lastKey) return;
  if (local) {
    live.lastKey = key;
    live.local = local;
    renderLive();
    return;
  }
  if (!live.status?.ready || live.inflight) return;
  if (state.playing && now - live.lastAt < SEARCH_EVERY_MS) return;
  live.inflight = true;
  live.lastAt = now;
  live.lastKey = key;
  const [dataset, matchId] = state.key.split("/");
  const generation = state.generation;
  const url = `${matchUrl(dataset, matchId)}/live?period=${state.period.period}&row=${row}&k=${$("k").value}`;
  getJSON(url)
    .then((answer) => {
      if (generation !== state.generation) return;
      live.answer = answer;
      live.local = answer.query.searchable ? null : { reason: answer.query.reason };
      renderLive();
    })
    .catch((err) => {
      if (generation !== state.generation) return;
      live.local = { reason: `Search failed: ${err.message}` };
      live.lastKey = null;
      renderLive();
    })
    .finally(() => {
      live.inflight = false;
    });
}

// --- the live panel ------------------------------------------------------------------------

function renderLive() {
  renderQuery();
  renderForecasts();
  renderPrecedents();
}

function renderQuery() {
  const box = $("query");
  box.replaceChildren();
  if (!live.status?.ready) {
    box.append(el("div", "line", live.status?.error ? `Search unavailable: ${live.status.error}` : `Indexing the corpus for search… ${live.status ? `(${live.status.message})` : ""}`));
    box.append(el("small", "", "Playback works meanwhile."));
    return;
  }
  if (!state.period) {
    box.append(el("div", "line", "Pick a match, then play it: the possession in progress is searched as it unfolds."));
    return;
  }
  if (live.local) {
    box.append(el("div", "line", live.local.reason));
    if (live.local.frames !== undefined) {
      const bar = el("div", "progress");
      const fill = el("i");
      fill.style.width = `${(100 * live.local.frames) / 125}%`;
      bar.append(fill);
      box.append(bar);
    }
    return;
  }
  const answer = live.answer;
  if (!answer) return;
  const q = answer.query;
  const line = el("div", "line");
  line.append(el("b", q.team === "Home" ? "home" : "away", q.team), "in possession since", el("b", "", clock(q.start_row)));
  line.append(el("span", q.complete ? "tag final" : "tag", q.complete ? "5 s situation · final" : "live prefix"));
  box.append(line);
  const bar = el("div", "progress");
  const fill = el("i");
  fill.style.width = `${(100 * q.frames) / q.prefix_frames}%`;
  bar.append(fill);
  box.append(bar);
  const searched = answer.results.filter((r) => !r.error);
  const scored = searched.map((r) => `${METHOD_LABELS[r.method] || r.method} ${r.scored}`).join(", ");
  const seconds = (q.frames / 25).toFixed(1);
  const stateNote = searched.some((r) => STATE_METHODS.has(r.method))
    ? ` End state compares only the state at ${seconds} s, not the path there.`
    : "";
  box.append(
    el(
      "small",
      "",
      `Query: its first ${seconds} s of 5 s, compared with the first ${seconds} s of ` +
        `${live.status.situations.toLocaleString()} situations from other matches.${stateNote} ` +
        `Searched in ${answer.ms.toFixed(0)} ms; scored exactly: ${scored}.`,
    ),
  );
}

function renderForecasts() {
  const box = $("forecasts");
  box.replaceChildren();
  const answer = live.local ? null : live.answer;
  const results = answer ? answer.results.filter((r) => !r.error) : [];
  if (!results.length) {
    box.append(el("div", "empty", live.local ? "No forecast at this moment." : "Forecasts appear once a possession is searched."));
    return;
  }
  const reveal = $("reveal").checked && answer.actual;
  const columns = results.length;
  results[0].forecasts.forEach((first, t) => {
    const grid = el("div", "forecast");
    grid.style.gridTemplateColumns = `92px repeat(${columns}, minmax(0, 1fr))`;
    grid.append(el("div", "target", TARGET_LABELS[first.target] || pretty(first.target)));
    grid.append(el("div", "col", ""));
    for (const r of results) grid.append(el("div", "col", METHOD_LABELS[r.method] || r.method));
    const actual = reveal ? answer.actual[first.target] : null;
    first.classes.forEach((name, c) => {
      grid.append(el("div", name === actual ? "cls actual" : "cls", pretty(name)));
      for (const r of results) {
        const f = r.forecasts[t];
        const share = f.probabilities[c];
        const cell = el("div", "cell");
        if (r.method === live.method) cell.classList.add("col-active");
        const fill = el("i");
        fill.style.width = `${(100 * share).toFixed(1)}%`;
        const tick = el("em");
        tick.style.left = `${(100 * f.base_rate[c]).toFixed(1)}%`;
        cell.append(fill, tick, el("span", "", `${Math.round(100 * share)}%`));
        cell.title =
          `${METHOD_LABELS[r.method] || r.method} · ${pretty(name)}: ${(100 * share).toFixed(1)}% ` +
          `(base rate ${(100 * f.base_rate[c]).toFixed(1)}%, ${f.labelled} labelled precedents)`;
        grid.append(cell);
      }
    });
    box.append(grid);
  });
  if ($("reveal").checked && !answer.actual) {
    box.append(el("div", "empty", "This possession has no labelled outcome (it is not in the corpus)."));
  }
}

function renderMethodTabs() {
  const tabs = $("method-tabs");
  tabs.replaceChildren();
  for (const method of live.status?.methods || []) {
    const button = el("button", "", METHOD_LABELS[method] || method);
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(method === live.method));
    button.addEventListener("click", () => selectMethod(method));
    tabs.append(button);
  }
}

function selectMethod(method) {
  if (!live.status?.methods.includes(method)) return;
  live.method = method;
  renderMethodTabs();
  renderForecasts();
  renderPrecedents();
}

function outcomePills(outcome) {
  const box = el("div", "labels");
  if (!outcome) return box;
  for (const [target, value] of Object.entries(outcome)) {
    if (value === null) continue;
    const label = target === "final_third" ? (value === "yes" ? "final third" : "not final third") : pretty(value);
    const pill = el("span", value === "shot" ? "pill shot" : "pill", label);
    pill.title = TARGET_LABELS[target] || target;
    box.append(pill);
  }
  return box;
}

// the answer of the distance whose precedents are listed
function listedResult() {
  const answer = live.local ? null : live.answer;
  return answer?.results.find((r) => r.method === live.method);
}

function renderPrecedents() {
  const list = $("precedent-list");
  list.replaceChildren();
  const result = listedResult();
  const sub = $("method-sub");
  if (!result) {
    sub.textContent = "";
    list.append(el("li", "empty", "Nothing retrieved yet."));
    return;
  }
  if (result.error) {
    sub.textContent = "";
    list.append(el("li", "empty", `Could not search: ${result.error}`));
    return;
  }
  const seconds = (result.frames / 25).toFixed(1);
  // One moment's lower bound is its distance, so a state distance prunes nothing.
  sub.textContent = STATE_METHODS.has(result.method)
    ? `The ${result.precedents.length} nearest by their state at ${seconds} s: where the ball and both teams are ` +
      `and how they move then, not how they got there. All ${result.candidates.toLocaleString()} compared, ` +
      `${result.ms.toFixed(1)} ms. Click one to preview it; it pauses at that moment.`
    : `The ${result.precedents.length} nearest by their first ${seconds} s. ` +
      `${result.scored.toLocaleString()} of ${result.candidates.toLocaleString()} scored exactly (the rest pruned by the lower bound), ${result.ms.toFixed(1)} ms. Click one to preview it.`;
  result.precedents.forEach((p, i) => {
    const key = `${p.match_id}/${p.id}`;
    const li = el("li", key === live.selected ? "selected" : "");
    const where = el("div", "where", `${p.dataset}/${p.match_id}`);
    where.append(el("small", "", `P${p.period} ${clock(p.start_row)}`));
    li.append(el("span", "rank", i + 1), where, el("span", "dist", `d ${p.distance.toFixed(3)}`), outcomePills(p.outcome));
    li.addEventListener("click", () => openPreview(p));
    list.append(li);
  });
}

// --- the precedent preview -------------------------------------------------------------------

const previewCanvas = $("preview-pitch");
const previewCtx = previewCanvas.getContext("2d");
let previewView = { scale: 1, cx: 0, cy: 0, width: 1, height: 1 };

async function openPreview(precedent) {
  const key = `${precedent.match_id}/${precedent.id}`;
  const result = listedResult();
  live.selected = key;
  live.previewMoment = result && STATE_METHODS.has(result.method) ? result.frames - 1 : null;
  renderPrecedents();
  $("preview").hidden = false;
  $("preview-title").textContent = `${precedent.dataset}/${precedent.match_id} · P${precedent.period} ${clock(precedent.start_row)}`;
  $("preview-outcome").textContent = "Loading…";
  previewView = makeView(previewCanvas, 3);
  try {
    const situation = await getJSON(`/api/situations/${encodeURIComponent(precedent.match_id)}/${encodeURIComponent(precedent.id)}`);
    if (live.selected !== key) return;
    live.preview = situation;
    live.previewStart = performance.now();
    const o = situation.outcome;
    $("preview-outcome").textContent = o
      ? `${situation.team} in possession → next ${pretty(o.next_action ?? "?")}, ends in ${pretty(o.possession_end ?? "?")}`
      : situation.team;
  } catch (err) {
    $("preview-outcome").textContent = `Could not load it: ${err.message}`;
  }
  $("preview").scrollIntoView({ block: "nearest" });
}

function closePreview() {
  live.selected = null;
  live.preview = null;
  $("preview").hidden = true;
  renderPrecedents();
}

// The preview's frame `elapsed` frames after it opened: its 5 s at real speed, pausing at the
// compared moment (if there is one) and on the last frame, then looping.
function previewRow(elapsed, n, moment) {
  const hold = moment === null ? 0 : MOMENT_HOLD_FRAMES;
  const t = elapsed % (n + hold + END_HOLD_FRAMES);
  if (moment === null || t <= moment) return Math.min(n - 1, Math.floor(t));
  if (t <= moment + hold) return moment;
  return Math.min(n - 1, Math.floor(t - hold));
}

function strokeRing(ctx, v, [x, y], color, radius) {
  if (x === null || y === null || Number.isNaN(x) || Number.isNaN(y)) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(px(v, x), py(v, y), radius, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.restore();
}

function drawPreview(now) {
  const s = live.preview;
  if (!s || $("preview").hidden) return;
  const ctx = previewCtx;
  ctx.clearRect(0, 0, previewView.width, previewView.height);
  drawPitch(ctx, previewView);
  const n = s.frames.length;
  const moment = live.previewMoment === null ? null : Math.min(n - 1, live.previewMoment);
  const row = previewRow(((now - live.previewStart) / 1000) * 25, n, moment);
  const frame = s.frames[row];
  const ball = s.frames.slice(0, row + 1).map((f) => f[0]);
  strokePath(ctx, previewView, ball, "rgba(255,255,255,0.75)", Math.max(1.5, 0.25 * previewView.scale), []);
  const query = live.answer && !live.local ? live.answer.query_ball : [];
  if (query.length) {
    // a state distance does not compare the query's route, only where it has got to
    ctx.save();
    if (moment !== null) ctx.globalAlpha = 0.35;
    strokePath(ctx, previewView, query, css("--accent"), Math.max(1.5, 0.3 * previewView.scale), [5, 4]);
    ctx.restore();
  }
  drawPlayers(ctx, previewView, (i) => frame[i] || [null, null], s.n_home, 1 + s.n_home + s.n_away, Math.max(2.5, 0.8 * previewView.scale));
  if (moment !== null) {
    const ring = Math.max(6, 2.2 * previewView.scale);
    strokeRing(ctx, previewView, s.frames[moment][0], "rgba(255,255,255,0.9)", ring);
    if (query[moment]) strokeRing(ctx, previewView, query[moment], css("--accent"), ring);
  }
  ctx.fillStyle = "rgba(255,255,255,0.8)";
  ctx.font = "600 11px system-ui, sans-serif";
  const compared = moment !== null && row === moment ? "   · the moment End state compared" : "";
  ctx.fillText(`attacking →   ${(row / 25).toFixed(1)} s${compared}`, 10, 16);
}

function openInReplay() {
  const s = live.preview;
  if (!s) return;
  if (state.period) {
    const [dataset, matchId] = state.key.split("/");
    state.back = { dataset, matchId, period: state.period.period, row: Math.floor(state.pos) };
  }
  openMatch(s.dataset, s.match_id, s.period, s.start_row, false);
}

function renderBack() {
  const button = $("back");
  button.hidden = !state.back;
  if (state.back) button.textContent = `← Back to ${state.back.matchId} ${clock(state.back.row)}`;
}

// --- playback ----------------------------------------------------------------------------

let lastTick = null;

function tick(now) {
  if (state.playing && lastTick !== null && state.period) {
    const row = Math.floor(state.pos);
    if (frameAt(row) && frameAt(Math.min(row + 1, state.period.n_frames - 1))) {
      state.pos += ((now - lastTick) / 1000) * 25 * state.speed;
    }
    if (state.pos >= state.period.n_frames - 1) {
      state.pos = state.period.n_frames - 1;
      setPlaying(false);
    }
  }
  lastTick = now;
  if (state.period) {
    ensureChunks();
    drawFrame();
    drawTimeline();
    updateReadouts();
    maybeSearch(now);
  }
  drawPreview(now);
  requestAnimationFrame(tick);
}

const ICONS = {
  play: '<svg viewBox="0 0 24 24"><path d="M8 5.5v13a1 1 0 0 0 1.5.86l10.5-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5Z"/></svg>',
  pause: '<svg viewBox="0 0 24 24"><rect x="6" y="5" width="4.2" height="14" rx="1.2"/><rect x="13.8" y="5" width="4.2" height="14" rx="1.2"/></svg>',
};

function setPlaying(playing) {
  state.playing = playing && !!state.period;
  $("play").innerHTML = state.playing ? ICONS.pause : ICONS.play;
  $("play").setAttribute("aria-label", state.playing ? "Pause" : "Play");
  if (!state.playing) saveHash();
}

function seek(row) {
  if (!state.period) return;
  state.pos = Math.min(Math.max(0, row), state.period.n_frames - 1);
  saveHash();
}

function stepPossession(direction) {
  const row = Math.floor(state.pos);
  const list = state.periodPossessions;
  const next = direction > 0 ? list.find((p) => p.start > row) : list.findLast((p) => p.start < row - 1);
  if (next) seek(next.start);
}

// --- events list (left, the other tab) ------------------------------------------------------

function eventMatchesFilter(e) {
  const filter = $("event-filter").value;
  if (filter === "all") return true;
  if (filter === "turnover") return TURNOVERS.has(e.type);
  return e.type === filter;
}

function renderEventList() {
  const list = $("event-list");
  list.replaceChildren();
  let shown = 0;
  state.periodEvents.forEach((e, index) => {
    if (!eventMatchesFilter(e)) return;
    shown += 1;
    const li = el("li", e.team === "Home" ? "home" : "away");
    li.dataset.index = index;
    li.title = e.team;
    const label = el("span", "", e.type.toLowerCase());
    if (e.type === "SHOT") {
      li.classList.add("shot");
      label.append(el("b", "badge", e.team.toUpperCase()));
    }
    li.append(el("time", "", clock(e.start)), label);
    li.addEventListener("click", () => seek(Math.max(0, e.start - LEAD_IN_FRAMES)));
    list.append(li);
  });
  $("event-count").textContent = shown;
  state.lastEvent = -1;
}

function updateCurrentEvent(row) {
  const current = lastStartingBy(state.periodEvents, row);
  if (current === state.lastEvent) return;
  state.lastEvent = current;
  const list = $("event-list");
  list.querySelector("li.current")?.classList.remove("current");
  // the last listed event at or before the playhead
  let item = null;
  for (const li of list.children) {
    if (Number(li.dataset.index) <= current) item = li;
    else break;
  }
  if (item) {
    item.classList.add("current");
    if (state.list === "events") item.scrollIntoView({ block: "nearest" });
  }
}

function updateEventFlash(row) {
  const e = state.periodEvents[lastStartingBy(state.periodEvents, row)];
  const flash = $("event-flash");
  if ($("flash").checked && e && row - e.start < FLASH_FRAMES && e.type !== "CHALLENGE") {
    flash.hidden = false;
    flash.replaceChildren(el("i", `dot ${e.team === "Home" ? "home" : "away"}`), `${e.team} · ${e.type.toLowerCase()}`);
  } else {
    flash.hidden = true;
  }
}

function stepEvent(direction) {
  const events = state.periodEvents.filter(eventMatchesFilter);
  const row = Math.floor(state.pos) + LEAD_IN_FRAMES; // match the lead-in used when jumping
  const next =
    direction > 0 ? events.find((e) => e.start > row) : events.findLast((e) => e.start < row - 1);
  if (next) seek(Math.max(0, next.start - LEAD_IN_FRAMES));
}

// Which list the left panel shows: the period's possessions or its events.
const LIST_KEY = "live-browser:list";

function setList(name, remember = true) {
  state.list = name;
  const events = name === "events";
  for (const button of $("list-tabs").children) {
    button.setAttribute("aria-selected", String(button.dataset.list === name));
  }
  $("possession-list").hidden = events;
  $("possession-filter").hidden = events;
  $("event-list").hidden = !events;
  $("event-filter").hidden = !events;
  const current = $(events ? "event-list" : "possession-list").querySelector("li.current");
  current?.scrollIntoView({ block: "nearest" });
  if (!remember) return;
  try {
    localStorage.setItem(LIST_KEY, name);
  } catch {
    // storage unavailable: the choice lasts until the page is reloaded
  }
}

for (const button of $("list-tabs").children) {
  button.addEventListener("click", () => setList(button.dataset.list));
}

{
  let saved = "possessions";
  try {
    saved = localStorage.getItem(LIST_KEY) === "events" ? "events" : "possessions";
  } catch {
    saved = "possessions";
  }
  setList(saved, false);
}

// --- choosing a match and a period ---------------------------------------------------------

function selectPeriod(periodNumber, row = 0) {
  const ov = state.overview;
  state.period = ov.periods.find((p) => p.period === periodNumber) || ov.periods[0];
  for (const button of $("periods").children) {
    button.setAttribute("aria-selected", String(Number(button.dataset.period) === state.period.period));
  }
  state.periodEvents = ov.events
    .filter((e) => e.period === state.period.period)
    .sort((a, b) => a.start - b.start);
  mergeSituations();
  renderPossessionList();
  renderEventList();
  live.lastKey = null;
  seek(row);
}

async function openMatch(dataset, matchId, period = null, row = 0, clearBack = true) {
  const key = `${dataset}/${matchId}`;
  setPlaying(false);
  state.generation += 1;
  state.chunks.clear();
  state.key = key;
  state.overview = null;
  state.period = null;
  state.situations = [];
  state.periodPossessions = [];
  state.periodEvents = [];
  if (clearBack) state.back = null;
  renderBack();
  live.answer = null;
  live.local = null;
  live.lastKey = null;
  renderMatchList();
  $("match-title").textContent = matchId;
  $("dataset-chip").hidden = false;
  $("dataset-chip").textContent = dataset;
  $("periods").replaceChildren();
  $("possession-list").replaceChildren();
  $("event-list").replaceChildren();
  $("event-flash").hidden = true;
  $("play").disabled = true;
  setStatus("Loading match…");
  $("possession").replaceChildren();
  renderLive();

  const generation = state.generation;
  let overview;
  try {
    overview = await getJSON(matchUrl(dataset, matchId));
  } catch (err) {
    setStatus(`Could not open ${key}: ${err.message}`);
    return;
  }
  if (generation !== state.generation) return;
  state.overview = overview;
  for (const p of overview.periods) {
    const button = el("button", "", `Period ${p.period}`);
    button.dataset.period = p.period;
    button.setAttribute("role", "tab");
    button.title = `${clock(p.n_frames)} · ball tracked in ${Math.round(100 * p.ball_tracked)}% of frames`;
    button.addEventListener("click", () => {
      setPlaying(false);
      selectPeriod(p.period);
    });
    $("periods").append(button);
  }
  setStatus("");
  $("play").disabled = false;
  selectPeriod(period ?? overview.periods[0].period, row);
  loadSituations();
}

const COLLAPSED_KEY = "live-browser:collapsed";
const collapsed = new Set(
  (() => {
    try {
      return JSON.parse(localStorage.getItem(COLLAPSED_KEY) || "[]");
    } catch {
      return [];
    }
  })(),
);

function toggleGroup(dataset) {
  if (collapsed.has(dataset)) collapsed.delete(dataset);
  else collapsed.add(dataset);
  try {
    localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...collapsed]));
  } catch {
    // storage unavailable: the choice lasts until the page is reloaded
  }
  renderMatchList();
}

function renderMatchList() {
  const filter = $("filter").value.trim().toLowerCase();
  const nav = $("match-list");
  nav.replaceChildren();
  const datasets = [...new Set(state.matches.map((m) => m.dataset))];
  for (const dataset of datasets) {
    const all = state.matches.filter((m) => m.dataset === dataset);
    const shown = all.filter((m) => !filter || `${m.dataset}/${m.match_id}`.toLowerCase().includes(filter));
    if (!shown.length) continue;
    const open = !!filter || !collapsed.has(dataset);

    const heading = el("button", "group");
    heading.setAttribute("aria-expanded", String(open));
    const chevron = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    chevron.setAttribute("viewBox", "0 0 24 24");
    chevron.innerHTML = '<path d="m9 6 6 6-6 6"/>';
    const total = el("b", "", filter ? `${shown.length}/${all.length}` : all.length);
    if (!open && all.some((m) => `${m.dataset}/${m.match_id}` === state.key)) heading.classList.add("has-active");
    heading.append(chevron, el("span", "", dataset));
    if (live.status?.synthetic_datasets?.includes(dataset)) {
      const tag = el("i", "synthetic", "synthetic");
      tag.title = "Simulated play: watched and searched from, never a precedent";
      heading.append(tag);
    }
    heading.append(total);
    heading.addEventListener("click", () => toggleGroup(dataset));
    nav.append(heading);
    if (!open) continue;

    for (const m of shown) {
      const key = `${m.dataset}/${m.match_id}`;
      const button = el("button", "match", m.match_id);
      button.classList.toggle("active", key === state.key);
      button.addEventListener("click", () => openMatch(m.dataset, m.match_id));
      nav.append(button);
    }
  }
}

// --- the URL hash: #/<dataset>/<match_id>?p=<period>&t=<row> ---------------------------------

function saveHash() {
  if (!state.period) return;
  const [dataset, matchId] = state.key.split("/");
  history.replaceState(null, "", `#/${encodeURIComponent(dataset)}/${encodeURIComponent(matchId)}?p=${state.period.period}&t=${Math.floor(state.pos)}`);
}

function readHash() {
  const m = location.hash.match(/^#\/([^/]+)\/([^?]+)(?:\?(.*))?$/);
  if (!m) return null;
  const params = new URLSearchParams(m[3] || "");
  return {
    dataset: decodeURIComponent(m[1]),
    matchId: decodeURIComponent(m[2]),
    period: params.has("p") ? Number(params.get("p")) : null,
    row: Number(params.get("t") || 0),
  };
}

// --- the search's status ----------------------------------------------------------------------

async function pollStatus() {
  try {
    live.status = await getJSON("/api/status");
  } catch {
    live.status = null;
  }
  renderMatchList(); // the status says which datasets are synthetic
  const chip = $("search-status");
  const s = live.status;
  chip.className = "search-status";
  if (s?.ready) {
    chip.classList.add("ready");
    chip.textContent = `Search ready · ${s.situations.toLocaleString()} situations`;
    chip.title = `${s.situations} situations from ${s.matches} matches (${s.datasets.join(", ")}), indexed in ${s.seconds} s`;
    if (!live.method) live.method = s.methods.includes("interaction") ? "interaction" : s.methods[0];
    renderMethodTabs();
    live.lastKey = null; // search the current moment now
    loadSituations();
  } else if (s?.error) {
    chip.textContent = "Search unavailable";
    chip.title = s.error;
  } else {
    chip.classList.add("loading");
    chip.textContent = "Indexing…";
    chip.title = s ? s.message : "waiting for the server";
    setTimeout(pollStatus, 800);
  }
  renderLive();
}

// --- wiring ------------------------------------------------------------------------------------

$("play").addEventListener("click", () => setPlaying(!state.playing));
$("speed").addEventListener("change", (event) => {
  state.speed = Number(event.target.value);
});
$("filter").addEventListener("input", renderMatchList);
$("possession-filter").addEventListener("change", renderPossessionList);
$("event-filter").addEventListener("change", () => {
  renderEventList();
  updateCurrentEvent(Math.floor(state.pos));
});
$("k").addEventListener("change", () => {
  live.lastKey = null;
});
$("reveal").addEventListener("change", renderForecasts);
$("preview-close").addEventListener("click", closePreview);
$("preview-open").addEventListener("click", openInReplay);
$("back").addEventListener("click", () => {
  const b = state.back;
  if (b) openMatch(b.dataset, b.matchId, b.period, b.row);
});

const SPEEDS = [...$("speed").options].map((o) => Number(o.value));

const PANELS_KEY = "live-browser:hidden-panels";

function setPanel(side, hidden, remember = true) {
  document.body.classList.toggle(`hide-${side}`, hidden);
  $(`toggle-${side}`).setAttribute("aria-pressed", String(!hidden));
  if (!remember) return;
  const value = ["left", "right"].filter((s) => document.body.classList.contains(`hide-${s}`));
  try {
    localStorage.setItem(PANELS_KEY, JSON.stringify(value));
  } catch {
    // storage unavailable: the layout lasts until the page is reloaded
  }
  layout();
}

function togglePanel(side) {
  setPanel(side, !document.body.classList.contains(`hide-${side}`));
}

{
  let hidden = [];
  try {
    hidden = JSON.parse(localStorage.getItem(PANELS_KEY) || "[]");
  } catch {
    hidden = [];
  }
  for (const side of ["left", "right"]) setPanel(side, hidden.includes(side), false);
}

$("toggle-left").addEventListener("click", () => togglePanel("left"));
$("toggle-right").addEventListener("click", () => togglePanel("right"));

document.addEventListener("keydown", (event) => {
  if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const panel = { m: "left", f: "right" }[event.key];
  if (panel) {
    event.preventDefault();
    togglePanel(panel);
    return;
  }
  const method = live.status?.methods[Number(event.key) - 1];
  if (method) {
    event.preventDefault();
    selectMethod(method);
    return;
  }
  if (event.key === "e") {
    event.preventDefault();
    setList(state.list === "events" ? "possessions" : "events");
    return;
  }
  if (event.key === "o") {
    event.preventDefault();
    $("reveal").checked = !$("reveal").checked;
    renderForecasts();
    return;
  }
  if (event.key === "Escape" && live.preview) {
    closePreview();
    return;
  }
  if (!state.period) return;
  const jump = (event.shiftKey ? 30 : 5) * 25;
  const actions = {
    " ": () => setPlaying(!state.playing),
    ArrowRight: () => seek(state.pos + jump),
    ArrowLeft: () => seek(state.pos - jump),
    ".": () => (setPlaying(false), seek(Math.floor(state.pos) + 1)),
    ",": () => (setPlaying(false), seek(Math.floor(state.pos) - 1)),
    n: () => (state.list === "events" ? stepEvent(1) : stepPossession(1)),
    p: () => (state.list === "events" ? stepEvent(-1) : stepPossession(-1)),
    "]": () => changeSpeed(1),
    "[": () => changeSpeed(-1),
  };
  const action = actions[event.key];
  if (action) {
    event.preventDefault();
    action();
  }
});

function changeSpeed(direction) {
  const index = SPEEDS.indexOf(state.speed) + direction;
  if (index < 0 || index >= SPEEDS.length) return;
  state.speed = SPEEDS[index];
  $("speed").value = String(state.speed);
}

function layout() {
  readColors();
  view = makeView(pitchCanvas, 4);
  timelineRect = resizeCanvas(timeline);
  if (!$("preview").hidden) previewView = makeView(previewCanvas, 3);
  drawFrame();
  drawTimeline();
}

new ResizeObserver(layout).observe($("pitch").parentElement);
new ResizeObserver(() => {
  if (!$("preview").hidden) previewView = makeView(previewCanvas, 3);
}).observe(previewCanvas.parentElement);
window.addEventListener("resize", layout);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", layout);
document.addEventListener("click", (event) => event.target.closest?.("button")?.blur());

async function start() {
  setPlaying(false);
  layout();
  renderLive();
  pollStatus();
  try {
    state.matches = await getJSON("/api/matches");
  } catch (err) {
    setStatus(`Could not list the corpus: ${err.message}`);
    return;
  }
  renderMatchList();
  const fromHash = readHash();
  if (fromHash) openMatch(fromHash.dataset, fromHash.matchId, fromHash.period, fromHash.row);
  requestAnimationFrame(tick);
}

start();
