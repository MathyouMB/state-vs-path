// Corpus browser: pick a prepared match, then play its tracking back on a pitch.
//
// The server (server.py) sends a match overview as JSON and the tracking in float32
// chunks of CHUNK frames: per frame the ball, the home slots, then the away slots, each
// (x, y) in metres from the centre spot with y up. NaN means not tracked. Frames are
// addressed by row index within a period.
"use strict";

const CHUNK = 750; // 30 s at 25 Hz
const PREFETCH = 2; // chunks fetched ahead of the playhead
const KEEP = 12; // chunks kept in memory per match
const PITCH = { length: 105, width: 68 };
const TRAIL_FRAMES = 50; // 2 s of ball trail
const FLASH_FRAMES = 40; // how long an event label stays up
const TURNOVERS = new Set(["BALL LOST", "BALL OUT", "RECOVERY"]);

const $ = (id) => document.getElementById(id);
// Theme colours, read from the CSS tokens once per layout or theme change, not per draw.
const COLOR_TOKENS = ["--home", "--away", "--ball", "--pitch", "--pitch-line", "--text", "--muted", "--accent"];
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
  period: null, // the period's entry in overview.periods
  pos: 0, // playhead, a fractional row index
  playing: false,
  speed: 1,
  chunks: new Map(), // "period:index" -> Float32Array | Promise
  generation: 0, // bumped when a new match is opened, to drop stale fetches
  periodEvents: [],
  periodPossessions: [],
  lastListed: -1,
};

// --- helpers ------------------------------------------------------------------------

function clock(row) {
  const seconds = Math.max(0, row) / state.overview.frame_rate_hz;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

// Index of the last item whose .start <= row, or -1 (items sorted by start).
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
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `${response.status} ${response.statusText}`);
  }
  return response.json();
}

function matchUrl(dataset, matchId) {
  return `/api/matches/${encodeURIComponent(dataset)}/${encodeURIComponent(matchId)}`;
}

function setStatus(text) {
  $("status").textContent = text;
}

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
  const url =
    `${matchUrl(dataset, matchId)}/tracking?period=${period.period}` +
    `&start=${index * CHUNK}&count=${CHUNK}`;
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

// The frame at an integer row as a Float32Array view, or null while it is loading.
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
  if (state.pos % CHUNK < TRAIL_FRAMES) requestChunk(index - 1); // for the trail
}

// --- drawing the pitch --------------------------------------------------------------

const pitchCanvas = $("pitch");
const pitchCtx = pitchCanvas.getContext("2d");
let view = { scale: 1, cx: 0, cy: 0 };

function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  canvas.getContext("2d").setTransform(ratio, 0, 0, ratio, 0, 0);
  return rect;
}

function layoutPitch() {
  const rect = resizeCanvas(pitchCanvas);
  const margin = 4; // metres of grass around the lines
  const scale = Math.min(
    rect.width / (PITCH.length + 2 * margin),
    rect.height / (PITCH.width + 2 * margin),
  );
  view = { scale, cx: rect.width / 2, cy: rect.height / 2, width: rect.width, height: rect.height };
}

const px = (x) => view.cx + x * view.scale;
const py = (y) => view.cy - y * view.scale; // data y points up

function drawPitch(ctx) {
  const { scale } = view;
  const L = PITCH.length / 2;
  const W = PITCH.width / 2;
  ctx.fillStyle = css("--pitch");
  const grass = 4 * scale;
  ctx.beginPath();
  ctx.roundRect(px(-L) - grass, py(W) - grass, PITCH.length * scale + 2 * grass, PITCH.width * scale + 2 * grass, 10);
  ctx.fill();

  // mowing stripes
  ctx.fillStyle = "rgba(255,255,255,0.035)";
  for (let i = 0; i < 12; i += 2) {
    ctx.fillRect(px(-L + (i * PITCH.length) / 12), py(W), (PITCH.length / 12) * scale, PITCH.width * scale);
  }

  ctx.strokeStyle = css("--pitch-line");
  ctx.lineWidth = Math.max(1, 0.12 * scale);
  const rect = (x0, y0, x1, y1) => ctx.strokeRect(px(x0), py(y1), (x1 - x0) * scale, (y1 - y0) * scale);
  rect(-L, -W, L, W);
  ctx.beginPath();
  ctx.moveTo(px(0), py(W));
  ctx.lineTo(px(0), py(-W));
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(px(0), py(0), 9.15 * scale, 0, 2 * Math.PI);
  ctx.stroke();

  for (const side of [-1, 1]) {
    const goalLine = side * L;
    const box = (depth, half) =>
      rect(Math.min(goalLine, goalLine - side * depth), -half, Math.max(goalLine, goalLine - side * depth), half);
    box(16.5, 20.16);
    box(5.5, 9.16);
    // penalty arc: the part of the 9.15 m circle around the spot outside the box
    const spot = goalLine - side * 11;
    const angle = Math.acos(5.5 / 9.15);
    ctx.beginPath();
    if (side > 0) ctx.arc(px(spot), py(0), 9.15 * scale, Math.PI - angle, Math.PI + angle);
    else ctx.arc(px(spot), py(0), 9.15 * scale, -angle, angle);
    ctx.stroke();
    // goal
    ctx.strokeRect(px(side > 0 ? goalLine : goalLine - 2), py(3.66), 2 * scale, 7.32 * scale);
  }

  ctx.fillStyle = css("--pitch-line");
  for (const x of [-L + 11, 0, L - 11]) {
    ctx.beginPath();
    ctx.arc(px(x), py(0), Math.max(1.5, 0.25 * scale), 0, 2 * Math.PI);
    ctx.fill();
  }
}

function lerp(a, b, t) {
  if (Number.isNaN(b)) return a;
  if (Number.isNaN(a)) return NaN;
  return a + (b - a) * t;
}

function drawFrame() {
  const ctx = pitchCtx;
  ctx.clearRect(0, 0, view.width, view.height);
  drawPitch(ctx);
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

  if ($("trail").checked) drawTrail(ctx, row);

  const radius = Math.max(4, 0.9 * view.scale);
  const { n_home } = state.period;
  const teams = [
    [1, 1 + n_home, css("--home")],
    [1 + n_home, slots(state.period), css("--away")],
  ];
  for (const [from, to, color] of teams) {
    ctx.fillStyle = color;
    ctx.strokeStyle = "rgba(0,0,0,0.55)";
    ctx.lineWidth = 1.2;
    for (let i = from; i < to; i++) {
      const [x, y] = at(i);
      if (Number.isNaN(x) || Number.isNaN(y)) continue;
      ctx.beginPath();
      ctx.arc(px(x), py(y), radius, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  }

  const [bx, by] = at(0);
  if (!Number.isNaN(bx) && !Number.isNaN(by)) {
    ctx.fillStyle = css("--ball");
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px(bx), py(by), Math.max(3, 0.55 * view.scale), 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

function drawTrail(ctx, row) {
  ctx.lineWidth = Math.max(1.5, 0.25 * view.scale);
  ctx.lineCap = "round";
  let prev = null;
  for (let r = Math.max(0, row - TRAIL_FRAMES); r <= row; r++) {
    const f = frameAt(r);
    const point = f && !Number.isNaN(f[0]) ? [px(f[0]), py(f[1])] : null;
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

  // possession bands: home on the upper half, away on the lower
  const bandTop = 8;
  const bandHeight = (height - 22) / 2;
  for (const p of state.periodPossessions) {
    const home = p.team === "Home";
    ctx.fillStyle = home ? css("--home") : css("--away");
    ctx.globalAlpha = 0.7;
    ctx.beginPath();
    ctx.roundRect(x(p.start), home ? bandTop : bandTop + bandHeight + 2, Math.max(1, x(p.end + 1) - x(p.start)), bandHeight - 2, 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  // shots and set pieces as ticks below the bands
  for (const e of state.periodEvents) {
    if (e.type !== "SHOT" && e.type !== "SET PIECE") continue;
    ctx.fillStyle = e.type === "SHOT" ? css("--text") : css("--muted");
    const tall = e.type === "SHOT" ? 10 : 5;
    ctx.fillRect(Math.round(x(e.start)), height - 2 - tall, e.type === "SHOT" ? 2 : 1, tall);
  }

  // minute grid
  ctx.fillStyle = css("--muted");
  ctx.font = "10px system-ui, sans-serif";
  const perMinute = 60 * state.overview.frame_rate_hz;
  for (let m = 15; m * perMinute < n; m += 15) {
    ctx.fillRect(x(m * perMinute), 0, 1, 5);
    ctx.fillText(`${m}'`, x(m * perMinute) + 3, 7);
  }

  // playhead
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

// --- events list and readouts -------------------------------------------------------

function eventMatchesFilter(e) {
  const filter = $("event-filter").value;
  if (filter === "all") return true;
  if (filter === "turnover") return TURNOVERS.has(e.type);
  return e.type === filter;
}

function renderEventList() {
  const list = $("event-list");
  list.replaceChildren();
  state.periodEvents.forEach((e, index) => {
    if (!eventMatchesFilter(e)) return;
    const li = document.createElement("li");
    li.dataset.index = index;
    li.className = e.team === "Home" ? "home" : "away";
    li.title = e.team;
    const time = document.createElement("time");
    time.textContent = clock(e.start);
    const label = document.createElement("span");
    label.textContent = e.type.toLowerCase();
    if (e.type === "SHOT") {
      li.classList.add("shot");
      const badge = document.createElement("b");
      badge.className = "badge";
      badge.textContent = e.team.toUpperCase();
      label.append(badge);
    }
    li.append(time, label);
    li.addEventListener("click", () => seek(Math.max(0, e.start - 25))); // 1 s of lead-in
    list.append(li);
  });
  state.lastListed = -1;
}

function updateReadouts() {
  const row = Math.floor(state.pos);
  $("clock").textContent = clock(row);
  $("frame-no").textContent = `P${state.period.period} · row ${row} / ${state.period.n_frames - 1}`;

  const p = state.periodPossessions[lastStartingBy(state.periodPossessions, row)];
  const box = $("possession");
  box.replaceChildren();
  if (p && row <= p.end) {
    const team = document.createElement("b");
    team.className = p.team === "Home" ? "home" : "away";
    team.textContent = p.team;
    box.append(team, ` in possession · ${p.start_reason.toLowerCase()} → ${p.end_reason.toLowerCase().replaceAll("_", " ")}`);
  } else {
    box.textContent = "no possession";
  }

  const current = lastStartingBy(state.periodEvents, row);
  const flash = $("event-flash");
  const e = state.periodEvents[current];
  if ($("flash").checked && e && row - e.start < FLASH_FRAMES && e.type !== "CHALLENGE") {
    flash.hidden = false;
    const dot = document.createElement("i");
    dot.className = `dot ${e.team === "Home" ? "home" : "away"}`;
    flash.replaceChildren(dot, `${e.team} · ${e.type.toLowerCase()}`);
  } else {
    flash.hidden = true;
  }

  if (current !== state.lastListed) {
    state.lastListed = current;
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
      item.scrollIntoView({ block: "nearest" });
    }
  }
}

// --- playback -----------------------------------------------------------------------

let lastTick = null;

function tick(now) {
  if (state.playing && lastTick !== null && state.period) {
    const row = Math.floor(state.pos);
    // hold the playhead while the next frame is still loading, rather than skipping it
    if (frameAt(row) && frameAt(Math.min(row + 1, state.period.n_frames - 1))) {
      state.pos += ((now - lastTick) / 1000) * state.overview.frame_rate_hz * state.speed;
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
  }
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

function stepEvent(direction) {
  const events = state.periodEvents.filter(eventMatchesFilter);
  const row = Math.floor(state.pos) + 25; // match the 1 s lead-in used when jumping
  const next =
    direction > 0 ? events.find((e) => e.start > row) : events.findLast((e) => e.start < row - 1);
  if (next) seek(Math.max(0, next.start - 25));
}

// --- choosing a match and a period ---------------------------------------------------

function selectPeriod(periodNumber, row = 0) {
  const ov = state.overview;
  state.period = ov.periods.find((p) => p.period === periodNumber) || ov.periods[0];
  const p = state.period.period;
  state.periodEvents = ov.events.filter((e) => e.period === p).sort((a, b) => a.start - b.start);
  state.periodPossessions = ov.possessions.filter((e) => e.period === p).sort((a, b) => a.start - b.start);
  for (const button of $("periods").children) {
    button.setAttribute("aria-selected", String(Number(button.dataset.period) === p));
  }
  renderEventList();
  seek(row);
}

async function openMatch(dataset, matchId, period = null, row = 0) {
  const key = `${dataset}/${matchId}`;
  setPlaying(false);
  state.generation += 1;
  state.chunks.clear();
  state.key = key;
  state.overview = null;
  state.period = null;
  renderMatchList();
  $("match-title").textContent = matchId;
  $("dataset-chip").hidden = false;
  $("dataset-chip").textContent = dataset;
  $("periods").replaceChildren();
  $("event-list").replaceChildren();
  $("play").disabled = true;
  setStatus("Loading match…");
  $("possession").replaceChildren();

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
    const button = document.createElement("button");
    button.textContent = `Period ${p.period}`;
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
}

// Collapsed dataset groups are remembered in this browser only (a convenience; the page
// works the same if storage is unavailable).
const COLLAPSED_KEY = "corpus-browser:collapsed";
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
    // while filtering, every group with a match is open, so results are never hidden
    const open = !!filter || !collapsed.has(dataset);

    const heading = document.createElement("button");
    heading.className = "group";
    heading.setAttribute("aria-expanded", String(open));
    const chevron = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    chevron.setAttribute("viewBox", "0 0 24 24");
    chevron.innerHTML = '<path d="m9 6 6 6-6 6"/>';
    const name = document.createElement("span");
    name.textContent = dataset;
    const total = document.createElement("b");
    total.textContent = filter ? `${shown.length}/${all.length}` : all.length;
    if (!open && all.some((m) => `${m.dataset}/${m.match_id}` === state.key)) {
      heading.classList.add("has-active"); // the open match is inside this collapsed group
    }
    heading.append(chevron, name, total);
    heading.addEventListener("click", () => toggleGroup(dataset));
    nav.append(heading);
    if (!open) continue;

    for (const m of shown) {
      const key = `${m.dataset}/${m.match_id}`;
      const button = document.createElement("button");
      button.className = "match";
      button.dataset.key = key;
      button.textContent = m.match_id;
      button.classList.toggle("active", key === state.key);
      button.addEventListener("click", () => openMatch(m.dataset, m.match_id));
      nav.append(button);
    }
  }
}

// --- the URL hash: #/<dataset>/<match_id>?p=<period>&t=<row> --------------------------

function saveHash() {
  if (!state.period) return;
  const [dataset, matchId] = state.key.split("/");
  const hash = `#/${encodeURIComponent(dataset)}/${encodeURIComponent(matchId)}?p=${state.period.period}&t=${Math.floor(state.pos)}`;
  history.replaceState(null, "", hash);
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

// --- wiring -------------------------------------------------------------------------

$("play").addEventListener("click", () => setPlaying(!state.playing));
$("speed").addEventListener("change", (event) => {
  state.speed = Number(event.target.value);
});
$("filter").addEventListener("input", renderMatchList);
$("event-filter").addEventListener("change", renderEventList);

const SPEEDS = [...$("speed").options].map((o) => Number(o.value));

// --- side panels: hidden or shown, remembered in this browser ------------------------

const PANELS_KEY = "corpus-browser:hidden-panels";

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
  const panel = { m: "left", e: "right" }[event.key];
  if (panel) {
    event.preventDefault();
    togglePanel(panel);
    return;
  }
  if (!state.period) return;
  const second = state.overview.frame_rate_hz;
  const jump = event.shiftKey ? 30 * second : 5 * second;
  const actions = {
    " ": () => setPlaying(!state.playing),
    ArrowRight: () => seek(state.pos + jump),
    ArrowLeft: () => seek(state.pos - jump),
    ".": () => (setPlaying(false), seek(Math.floor(state.pos) + 1)),
    ",": () => (setPlaying(false), seek(Math.floor(state.pos) - 1)),
    n: () => stepEvent(1),
    p: () => stepEvent(-1),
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
  layoutPitch();
  timelineRect = resizeCanvas(timeline);
  drawFrame();
  drawTimeline();
}

new ResizeObserver(layout).observe($("pitch").parentElement);
window.addEventListener("resize", layout);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", layout);

// A clicked button keeps focus, and Space would then press it again (reopening a match)
// as well as toggling playback; drop the focus so the keys only drive the player.
document.addEventListener("click", (event) => event.target.closest?.("button")?.blur());

async function start() {
  setPlaying(false);
  layout();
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
