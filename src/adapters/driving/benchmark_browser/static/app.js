// Benchmark browser: read the results of `stratalign benchmark`, one benchmark at a time.
//
// The server (server.py) lists the benchmarks (one timestamped folder per
// `stratalign benchmark`, newest first, each with its benchmark.json; D17) and sends one
// benchmark's results.csv (one row per corpus size and query length, numbers parsed), run.json and
// benchmark.json as JSON. Latency is one exact k-NN query at a time; corpora above the
// real size are grown with augmented situations, for speed only (D15).
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const PANELS_KEY = "benchmark-browser-panels";
const TARGET_MS = 1000; // P4-b: interactive latency, < 1 s per k-NN query
const FRAME_SECONDS = 0.04; // 25 Hz
const WHOLE_FRAMES = 125; // a whole 5 s situation: the queries of benchmarks without `frames`
const SCALES = [
  { id: "log", label: "Log" },
  { id: "linear", label: "Linear" },
];
const SERIES = [
  { id: "latency_ms_median", label: "Median", color: "var(--s1)" },
  { id: "latency_ms_p95", label: "p95", color: "var(--s2)" },
  { id: "latency_ms_max", label: "Max", color: "var(--s3)" },
];
const METHOD_NAMES = {
  ball: "Ball only",
  multi_agent: "Multi-agent",
  interaction: "Interaction",
  end_state: "End state",
  end_state_dtw: "End-state DTW",
  end_state_hybrid: "End-state hybrid",
};
const DATASET_NAMES = { metrica: "Metrica", idsse: "IDSSE", pff: "PFF", soccertrack: "SoccerTrack" };
const STATUS_NAMES = { running: "Running", complete: "Complete", failed: "Failed", interrupted: "Interrupted" };

const $ = (id) => document.getElementById(id);

const state = {
  benchmarks: [], // the listing from /api/benchmarks, newest first
  cache: new Map(), // benchmark id -> its data (or a Promise while loading)
  bench: null, // the open benchmark's data
  scale: "log", // the latency chart's y scale
  length: null, // the query length picked, in frames (null: each benchmark's longest)
  overlay: "", // another benchmark's id, or ""
  other: null, // the overlaid benchmark's data
  hidden: new Set(), // latency series hidden in the chart
  focus: null, // the series hovered in the legend
};

// --- helpers ------------------------------------------------------------------------

const humanize = (s) => s.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const methodName = (m) => METHOD_NAMES[m] || (m ? m.replace(/_/g, " ") : "");
const datasetName = (d) => DATASET_NAMES[d] || d;
const framesOf = (row) => (row.frames === null || row.frames === undefined ? WHOLE_FRAMES : row.frames);
const lengthName = (frames) => `${+(frames * FRAME_SECONDS).toFixed(2)} s`;
const count = (n) => (n === null || n === undefined ? "–" : Math.round(n).toLocaleString("en-US"));

function ms(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  if (value >= 1000) return `${(value / 1000).toFixed(value >= 10000 ? 1 : 2)} s`;
  if (value >= 100) return `${Math.round(value)} ms`;
  if (value >= 10) return `${value.toFixed(1)} ms`;
  return `${value.toFixed(2)} ms`;
}

// Axis ticks: whole numbers where they are whole (10 ms, 1 s, 0.5 ms).
function tickMs(value) {
  return value >= 1000 ? `${+(value / 1000).toFixed(2)} s` : `${+value.toFixed(3)} ms`;
}

// "one thread" / "12 threads": how a benchmark bounded each query (older ones used one).
function threadsText(bench) {
  const hardware = (bench.record && bench.record.hardware) || (bench.run && bench.run.hardware) || {};
  const threads = bench.config.threads || hardware.threads_per_query || 1;
  return threads === 1 ? "one thread" : `${threads} threads`;
}

function bytes(n) {
  if (n === null || n === undefined) return "–";
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  return `${Math.round(n / 1e3)} KB`;
}

function percent(fraction, digits = 1) {
  if (fraction === null || fraction === undefined) return "–";
  return `${(100 * fraction).toFixed(digits)}%`;
}

// 1000000 -> "10⁶", 20000 -> "20k", 1500 -> "1.5k"
function sizeName(n) {
  const power = Math.log10(n);
  if (Number.isInteger(power) && power >= 3) return `10${String(power).replace(/./g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])}`;
  if (n >= 1e6) return `${+(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${+(n / 1e3).toFixed(1)}k`;
  return String(n);
}

function duration(seconds) {
  if (seconds === null || seconds === undefined) return "–";
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m < 60 ? `${m} min ${s} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

function when(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("en-CA", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(tag, attributes = {}, parent = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (parent) parent.append(node);
  return node;
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `${response.status} ${response.statusText}`);
  }
  return response.json();
}

function setStatus(text) {
  $("status").textContent = text;
}

// "Nice" linear ticks covering [lo, hi].
function linearTicks(lo, hi, wanted = 5) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / wanted;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * power).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
  return out;
}

// Ticks at 1, 2, 5 x 10^n inside [lo, hi] (both > 0); only powers of ten when the range is wide.
function logTicks(lo, hi) {
  const out = [];
  const wide = Math.log10(hi / lo) > 3;
  for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++) {
    for (const f of wide ? [1] : [1, 2, 5]) {
      const v = f * 10 ** p;
      if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
    }
  }
  return out;
}

// A y axis: value -> pixel, and its ticks. ``log`` needs positive values.
function yAxis(values, scale, top, bottom, extra = []) {
  const finite = [...values, ...extra].filter((v) => v !== null && v !== undefined && (scale !== "log" || v > 0));
  let lo = Math.min(...finite);
  let hi = Math.max(...finite);
  if (scale === "log") {
    lo /= 1.6;
    hi *= 1.6;
    const at = (v) => top + ((Math.log10(hi) - Math.log10(v)) / (Math.log10(hi) - Math.log10(lo))) * (bottom - top);
    return { at, ticks: logTicks(lo, hi), lo, hi };
  }
  lo = 0;
  hi *= 1.08;
  const at = (v) => top + ((hi - v) / (hi - lo)) * (bottom - top);
  return { at, ticks: linearTicks(lo, hi, 5).filter((v) => v <= hi), lo, hi };
}

// A log x axis over corpus sizes.
function xAxis(sizes, left, right) {
  const lo = Math.min(...sizes);
  const hi = Math.max(...sizes);
  if (lo === hi) return (v) => (left + right) / 2;
  const pad = (Math.log10(hi) - Math.log10(lo)) * 0.06;
  const a = Math.log10(lo) - pad;
  const b = Math.log10(hi) + pad;
  return (v) => left + ((Math.log10(v) - a) / (b - a)) * (right - left);
}

const unionSizes = (...benches) =>
  [...new Set(benches.filter(Boolean).flatMap((b) => b.results.map((r) => r.size)))].sort((a, b) => a - b);

const rowAt = (bench, size) => bench && bench.results.find((r) => r.size === size);

async function loadBenchmark(id) {
  if (!state.cache.has(id)) {
    const promise = getJSON(`/api/benchmarks/${encodeURIComponent(id)}`).then((data) => {
      state.cache.set(id, data);
      return data;
    });
    promise.catch(() => state.cache.delete(id));
    state.cache.set(id, promise);
  }
  return state.cache.get(id);
}

// --- sidebar ------------------------------------------------------------------------

function benchmarkSummary(b) {
  const parts = [];
  if (b.started_at) parts.push(when(b.started_at));
  if (b.method) parts.push(methodName(b.method));
  if (b.growing) parts.push("growing");
  return parts.join(" · ");
}

function renderList() {
  const nav = $("run-list");
  nav.replaceChildren();
  for (const b of state.benchmarks) {
    const button = el("button", "run");
    button.classList.toggle("active", Boolean(state.bench && state.bench.id === b.id));
    const title = el("div", "evaluation-title");
    title.append(el("b", "", b.label));
    if (b.status && b.status !== "complete") title.append(el("span", `status-pill ${b.status}`, STATUS_NAMES[b.status] || b.status));
    if (b.dirty) title.append(el("span", "status-pill dirty", "Uncommitted"));
    if (!b.has_record) title.append(el("span", "status-pill dirty", "No record"));
    if (b.exact === false) title.append(el("span", "status-pill failed", "Mismatch"));
    button.append(title, el("small", "", benchmarkSummary(b) || b.id));
    if (b.largest) {
      button.append(el("small", "", `${sizeName(b.largest.size)}: ${ms(b.largest.latency_ms_median)} median`));
    }
    button.title = [b.id, b.cpu || "", b.commit ? `commit ${b.commit.slice(0, 10)}${b.dirty ? " + uncommitted changes" : ""}` : "", b.error || ""]
      .filter(Boolean)
      .join("\n");
    button.addEventListener("click", () => openBenchmark(b.id));
    nav.append(button);
  }
}

// --- header -------------------------------------------------------------------------

function segmented(container, items, selected, onPick) {
  container.replaceChildren();
  for (const item of items) {
    const button = el("button", "", item.label);
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(item.id === selected));
    button.addEventListener("click", () => onPick(item.id));
    container.append(button);
  }
}

function renderHeader() {
  const bench = state.bench;
  $("run-title").textContent = bench.label;
  const chip = $("run-chip");
  chip.textContent = methodName(bench.method);
  chip.hidden = !bench.method;
  document.title = `${bench.label} · Benchmark Browser`;
  // one button per query length; none (so the empty control is hidden) for a single length
  const lengths = bench.lengths.length > 1 ? bench.lengths : [];
  const lengthItems = lengths.map((frames) => ({ id: frames, label: lengthName(frames) }));
  segmented($("lengths"), lengthItems, bench.length, (length) => update({ length }));
  segmented($("scales"), SCALES, state.scale, (scale) => update({ scale }));
}

// --- stat tiles ---------------------------------------------------------------------

function tile(labelText, value, note, cls = "") {
  const node = el("div", "tile card");
  node.append(el("div", "label", labelText));
  const big = el("div", `value ${cls}`.trim());
  if (Array.isArray(value)) {
    big.append(value[0]);
    big.append(el("small", "", value[1]));
  } else {
    big.append(value);
  }
  node.append(big);
  if (note) node.append(el("div", "note", note));
  return node;
}

function renderTiles() {
  const bench = state.bench;
  const tiles = $("tiles");
  tiles.replaceChildren();
  const last = bench.results[bench.results.length - 1];
  if (!last) {
    tiles.append(tile("Results", "None yet", bench.status === "running" ? "the benchmark is still running" : "no results.csv"));
    return;
  }
  const at = sizeName(last.size);
  const met = last.latency_ms_median < TARGET_MS;
  // A growing benchmark's first length starts each search; the later ones are updates.
  const noun = !bench.config.growing ? "query" : bench.length === bench.lengths[0] ? "start" : "update";
  const query = bench.lengths.length > 1 ? `${lengthName(bench.length)} ${noun}` : noun;
  tiles.append(
    tile(
      `Median ${query} at ${at}`,
      ms(last.latency_ms_median),
      `p95 ${ms(last.latency_ms_p95)} · max ${ms(last.latency_ms_max)}`,
      met ? "good" : "bad",
    ),
  );
  tiles.append(tile(`Pruned at ${at}`, percent(last.pruned_fraction_median, 2), `${count(last.scored_median)} scored exactly per query`));
  const verified = bench.results.reduce((sum, r) => sum + (r.verified || 0), 0);
  const identical = bench.results.every((r) => r.verified_identical);
  tiles.append(
    tile(
      "Exact results",
      identical ? [String(verified), `of ${verified}`] : "Mismatch",
      identical ? "queries identical to exhaustive search" : "a verified query differed from exhaustive search",
      identical ? "good" : "bad",
    ),
  );
  tiles.append(tile(`Index at ${at}`, bytes(last.index_bytes), `built in ${duration(last.build_seconds)}`));
}

// --- latency chart ------------------------------------------------------------------

function renderLegend() {
  const legend = $("legend");
  legend.replaceChildren();
  for (const s of SERIES) {
    const button = el("button", "legend-item");
    button.style.setProperty("--c", s.color);
    button.classList.toggle("off", state.hidden.has(s.id));
    button.setAttribute("aria-pressed", String(!state.hidden.has(s.id)));
    button.append(el("i"), s.label);
    button.addEventListener("click", () => {
      if (state.hidden.has(s.id)) state.hidden.delete(s.id);
      else state.hidden.add(s.id);
      renderLegend();
      renderLatency();
    });
    button.addEventListener("mouseenter", () => setFocus(s.id));
    button.addEventListener("mouseleave", () => setFocus(null));
    legend.append(button);
  }
  const target = el("span", "legend-item");
  target.style.setProperty("--c", "var(--bad)");
  target.style.cursor = "default";
  target.append(el("i", "dashed"), "1 s target");
  legend.append(target);
  if (state.other) {
    const mine = el("span", "legend-item");
    mine.style.setProperty("--c", "var(--muted)");
    mine.style.cursor = "default";
    mine.append(el("i"), state.bench.label);
    const theirs = el("span", "legend-item");
    theirs.style.setProperty("--c", "var(--muted)");
    theirs.style.cursor = "default";
    theirs.append(el("i", "dashed"), state.other.label);
    legend.append(mine, theirs);
  }
}

function setFocus(series) {
  state.focus = series;
  for (const group of $("latency").querySelectorAll(".series")) {
    group.classList.toggle("dim", series !== null && group.dataset.series !== series);
    group.classList.toggle("focus", series !== null && group.dataset.series === series);
  }
}

function frame(chart, margins) {
  chart.replaceChildren();
  const width = chart.clientWidth || 600;
  const height = chart.clientHeight || 300;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  return { width, height, left: margins.left, right: width - margins.right, top: margins.top, bottom: height - margins.bottom };
}

function drawAxes(chart, f, xAt, sizes, y, format) {
  const grid = svg("g", { class: "grid" }, chart);
  for (const v of y.ticks) {
    svg("line", { x1: f.left, x2: f.right, y1: y.at(v), y2: y.at(v) }, grid);
    svg("text", { x: f.left - 8, y: y.at(v) + 4, "text-anchor": "end" }, chart).textContent = format(v);
  }
  svg("line", { class: "axis", x1: f.left, x2: f.right, y1: f.bottom, y2: f.bottom }, chart);
  for (const size of sizes) {
    svg("text", { x: xAt(size), y: f.bottom + 17, "text-anchor": "middle" }, chart).textContent = sizeName(size);
  }
}

function drawSeries(chart, bench, field, color, xAt, y, other, attrs = {}) {
  const group = svg("g", { class: `series${other ? " other" : ""}`, ...attrs }, chart);
  group.style.setProperty("--c", color);
  const points = bench.results.filter((r) => r[field] !== null && r[field] !== undefined).map((r) => [xAt(r.size), y.at(r[field])]);
  svg("path", { d: points.map(([x, v], i) => `${i ? "L" : "M"}${x},${v}`).join(" "), style: `stroke:${color}` }, group);
  for (const [x, v] of points) svg("circle", { cx: x, cy: v, r: other ? 3.5 : 4, style: `fill:${color}` }, group);
  return group;
}

function renderLatency() {
  const bench = state.bench;
  const other = state.other;
  const chart = $("latency");
  $("tooltip").hidden = true;
  const f = frame(chart, { left: 62, right: 24, top: 22, bottom: 34 });
  const sizes = unionSizes(bench, other);
  const visible = SERIES.filter((s) => !state.hidden.has(s.id));
  const sub = `${bench.results.length} sizes, ${bench.config.queries || "?"} queries each, k = ${bench.config.k || "?"}`;
  const how = bench.config.growing
    ? "Each query followed a frame at a time, its answer updated (D37): a length's latency is the update reaching it, the first length's the search's start"
    : "One query at a time";
  $("latency-sub").textContent = `${sub}. ${how}, bounded on ${threadsText(bench)}${bench.cpu ? ` (${bench.cpu})` : ""}; the dashed red line is the 1 s target.`;
  if (!sizes.length) return;

  const values = [];
  for (const b of [bench, other].filter(Boolean)) for (const r of b.results) for (const s of visible) values.push(r[s.id]);
  if (!values.length) for (const r of bench.results) values.push(r.latency_ms_median);
  const y = yAxis(values, state.scale, f.top, f.bottom, [TARGET_MS]);
  const xAt = xAxis(sizes, f.left, f.right);
  drawAxes(chart, f, xAt, sizes, y, tickMs);

  svg("line", { class: "target-line", x1: f.left, x2: f.right, y1: y.at(TARGET_MS), y2: y.at(TARGET_MS) }, chart);
  svg("text", { class: "target-label", x: f.left + 6, y: y.at(TARGET_MS) - 6 }, chart).textContent = "1 s target";

  if (other) for (const s of visible) drawSeries(chart, other, s.id, s.color, xAt, y, true, { "data-series": s.id });
  for (const s of visible) drawSeries(chart, bench, s.id, s.color, xAt, y, false, { "data-series": s.id });

  // hover: a crosshair at the nearest size and a tooltip with every value there
  const crosshair = svg("line", { class: "crosshair", y1: f.top, y2: f.bottom, visibility: "hidden" }, chart);
  const hit = svg("rect", { class: "hit", x: 0, y: 0, width: f.width, height: f.height }, chart);
  hit.addEventListener("mousemove", (event) => {
    const rect = chart.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * f.width;
    const size = sizes.reduce((best, s) => (Math.abs(xAt(s) - x) < Math.abs(xAt(best) - x) ? s : best), sizes[0]);
    crosshair.setAttribute("x1", xAt(size));
    crosshair.setAttribute("x2", xAt(size));
    crosshair.setAttribute("visibility", "visible");
    showTooltip(size, (xAt(size) / f.width) * rect.width, rect.width);
  });
  hit.addEventListener("mouseleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    $("tooltip").hidden = true;
  });
  setFocus(state.focus);
}

function showTooltip(size, x, chartWidth) {
  const tip = $("tooltip");
  tip.replaceChildren();
  tip.append(el("h4", "", `${count(size)} situations`));
  const list = el("ol");
  for (const [bench, suffix] of [[state.bench, ""], [state.other, state.other ? ` · ${state.other.label}` : ""]]) {
    const row = rowAt(bench, size);
    if (!row) continue;
    for (const s of SERIES.filter((item) => !state.hidden.has(item.id))) {
      const li = el("li", suffix ? "base" : "");
      const name = el("span");
      const swatch = el("span", "swatch");
      swatch.style.setProperty("--c", s.color);
      name.append(swatch, `${s.label}${suffix}`);
      li.append(name, el("span", "", ms(row[s.id])));
      list.append(li);
    }
  }
  tip.append(list);
  tip.hidden = false;
  const tipWidth = tip.offsetWidth;
  const left = x + 14 + tipWidth > chartWidth ? x - 14 - tipWidth : x + 14;
  tip.style.left = `${Math.max(0, left)}px`;
  tip.style.top = "8px";
}

// --- where the time goes ------------------------------------------------------------

function renderSplit() {
  const box = $("split");
  box.replaceChildren();
  for (const r of state.bench.results) {
    const bound = r.bound_ms_median || 0;
    const refine = r.refine_ms_median || 0;
    const total = bound + refine;
    const row = el("div", "split-row");
    row.append(el("span", "size", count(r.size)));
    const bar = el("div", "split-bar");
    for (const [cls, value, name] of [["bound", bound, "Bounding"], ["refine", refine, "Refining"]]) {
      const share = total ? value / total : 0;
      const part = el("span", cls, share > 0.4 ? `${ms(value)} · ${Math.round(100 * share)}%` : "");
      part.style.width = `${100 * share}%`;
      part.title = `${name}: ${ms(value)} (${Math.round(100 * share)}%)`;
      bar.append(part);
    }
    row.append(bar, el("span", "total", ms(total)));
    box.append(row);
  }
  if (!state.bench.results.length) box.append(el("p", "sub", "No results yet."));
}

// --- pruning ------------------------------------------------------------------------

function renderPruning() {
  const bench = state.bench;
  const other = state.other;
  const chart = $("pruning");
  const f = frame(chart, { left: 62, right: 24, top: 18, bottom: 34 });
  const sizes = unionSizes(bench, other);
  if (!sizes.length) return;
  const values = [...sizes];
  for (const b of [bench, other].filter(Boolean)) for (const r of b.results) values.push(r.scored_median);
  const y = yAxis(values, "log", f.top, f.bottom);
  const xAt = xAxis(sizes, f.left, f.right);
  drawAxes(chart, f, xAt, sizes, y, (v) => sizeName(v));

  // brute force scores every candidate: about the corpus size
  const reference = svg("path", { class: "reference-line", d: sizes.map((s, i) => `${i ? "L" : "M"}${xAt(s)},${y.at(s)}`).join(" ") }, chart);
  reference.setAttribute("fill", "none");
  const last = sizes[sizes.length - 1];
  svg("text", { class: "reference-label", x: xAt(last) - 10, y: y.at(last) + 4, "text-anchor": "end" }, chart).textContent = "every candidate";
  if (other) drawSeries(chart, other, "scored_median", "var(--s1)", xAt, y, true);
  drawSeries(chart, bench, "scored_median", "var(--s1)", xAt, y, false);
}

// --- table --------------------------------------------------------------------------

function renderTable() {
  const bench = state.bench;
  const body = $("size-rows");
  body.replaceChildren();
  $("table-sub").textContent =
    "Latency per query (median over the timed queries, its 95th percentile and the slowest), " +
    "the median time bounding and refining, and how many candidates were scored exactly. " +
    "Exact: verified queries whose results equal an exhaustive search.";
  for (const r of bench.results) {
    const tr = el("tr");
    const cell = (text, cls = "num") => tr.append(el("td", cls, text));
    const latency = (v) => cell(ms(v), `num${v >= TARGET_MS ? " bad" : ""}`);
    cell(count(r.size));
    cell(count(r.augmented));
    cell(duration(r.build_seconds));
    cell(bytes(r.index_bytes));
    latency(r.latency_ms_median);
    latency(r.latency_ms_p95);
    latency(r.latency_ms_max);
    cell(ms(r.bound_ms_median));
    cell(ms(r.refine_ms_median));
    cell(count(r.scored_median));
    cell(percent(r.pruned_fraction_median, 2));
    cell(r.verified ? `${r.verified_identical ? "✓" : "✗"} ${r.verified}` : "–", r.verified_identical ? "good" : "bad");
    body.append(tr);
  }
}

// --- overlay ------------------------------------------------------------------------

function renderOverlayPicker() {
  const select = $("overlay");
  select.replaceChildren(new Option("None", ""));
  for (const b of state.benchmarks) {
    if (b.id === state.bench.id) continue;
    select.append(new Option(`${b.label}${b.method ? ` (${methodName(b.method)})` : ""}`, b.id));
  }
  select.value = state.overlay;
  $("overlay-field").hidden = state.benchmarks.length < 2;
}

// --- details ------------------------------------------------------------------------

function section(title) {
  const fragment = document.createDocumentFragment();
  fragment.append(el("h3", "", title));
  return fragment;
}

function keyValues(pairs) {
  const list = el("dl", "kv");
  for (const [name, value, numeric] of pairs) {
    if (value === null || value === undefined || value === "") continue;
    list.append(el("dt", "", name), el("dd", numeric ? "" : "text", String(value)));
  }
  return list;
}

function renderDetails() {
  const bench = state.bench;
  const body = $("details-body");
  body.replaceChildren();
  const record = bench.record;

  const s = section("Benchmark");
  if (record) {
    const git = record.git || {};
    const versions = Object.entries(record.versions || {}).filter(([, v]) => v);
    s.append(
      keyValues([
        ["Name", record.name],
        ["Folder", bench.id],
        ["Status", STATUS_NAMES[record.status] || record.status],
        ["Started", when(record.started_at)],
        ["Finished", when(record.finished_at)],
        ["Took", record.duration_seconds !== null && record.duration_seconds !== undefined ? duration(record.duration_seconds) : null],
        ["Commit", git.commit ? `${git.commit.slice(0, 10)}${git.branch ? ` (${git.branch})` : ""}` : null],
        ["Working tree", git.dirty ? "uncommitted changes" : null],
        ["Versions", versions.map(([k, v]) => `${k} ${v}`).join(", ")],
        ["Error", record.error],
      ]),
    );
    if (record.command) s.append(el("div", "path", record.command));
  } else {
    s.append(keyValues([["Folder", bench.id], ["Results written", when(bench.started_at)]]));
    s.append(el("div", "path", "No benchmark.json: an older benchmark, from before every benchmark had its own folder (D17)."));
  }
  body.append(s);

  const hardware = (record && record.hardware) || (bench.run && bench.run.hardware) || {};
  if (Object.keys(hardware).length) {
    const h = section("Hardware");
    h.append(
      keyValues([
        ["CPU", hardware.cpu],
        ["Cores", hardware.cores, true],
        ["Memory", hardware.memory_bytes ? bytes(hardware.memory_bytes) : null, true],
        ["Threads per query", hardware.threads_per_query, true],
        ["Platform", hardware.platform],
        ["Python", hardware.python, true],
        ["numpy", hardware.numpy, true],
        ["numba", hardware.numba, true],
      ]),
    );
    body.append(h);
  }

  const config = bench.config;
  if (Object.keys(config).length) {
    const c = section("Settings");
    c.append(
      keyValues(
        Object.entries(config).map(([name, value]) => [
          name === "k" ? "k" : humanize(name),
          Array.isArray(value) ? value.map(count).join(", ") : name === "method" ? methodName(value) : value,
          typeof value === "number",
        ]),
      ),
    );
    body.append(c);
  }

  const datasets = (record && record.datasets) || [];
  if (datasets.length || (record && record.corpus_dir)) {
    const d = section("Corpus");
    d.append(keyValues([["Datasets", datasets.map(datasetName).join(", ")], ["Prepared corpus", record && record.corpus_dir]]));
    d.append(el("div", "path", "Sizes above the real corpus are grown with augmented situations: speed only, never quality (D15)."));
    if (record && record.queries_from) {
      d.append(el("div", "path", `Queries drawn from ${record.queries_from}: only ever queries, never indexed (D35).`));
    }
    body.append(d);
  }

  const files = section("Files");
  files.append(el("div", "path", bench.path));
  body.append(files);
}

// --- state, address bar, opening benchmarks -----------------------------------------

function render() {
  renderList();
  renderHeader();
  renderTiles();
  renderLegend();
  renderLatency();
  renderSplit();
  renderPruning();
  renderTable();
  renderOverlayPicker();
  renderDetails();
  saveHash();
}

async function update(changes) {
  Object.assign(state, changes);
  if ("length" in changes) state.bench = prepare(state.bench.data, state.length);
  if ("overlay" in changes || "length" in changes) {
    state.other = null;
    if (state.overlay) {
      try {
        state.other = prepare(await loadBenchmark(state.overlay), state.bench.length, true);
      } catch (err) {
        setStatus(`Could not load the overlay: ${err.message}`);
        state.overlay = "";
      }
    }
  }
  render();
}

// A benchmark's rows for one query length: ``length`` if it has it, otherwise (unless
// ``exact``, for an overlay) its longest. ``data`` keeps every row.
function prepare(data, length = null, exact = false) {
  const config = (data.record && data.record.config) || (data.run && data.run.config) || {};
  const lengths = [...new Set(data.results.map(framesOf))].sort((a, b) => a - b);
  const shown = exact || lengths.includes(length) ? length : lengths[lengths.length - 1];
  const results = data.results.filter((r) => framesOf(r) === shown);
  return { ...data, data, config, lengths, length: shown, results };
}

async function openBenchmark(id, view = {}) {
  setStatus("");
  let data;
  try {
    data = await loadBenchmark(id);
  } catch (err) {
    setStatus(`Could not load ${id}: ${err.message}`);
    return;
  }
  if (view.length) state.length = view.length;
  state.bench = prepare(data, state.length);
  if (view.scale && SCALES.some((s) => s.id === view.scale)) state.scale = view.scale;
  const overlay = view.overlay !== undefined ? view.overlay : state.overlay;
  const valid = overlay && overlay !== id && state.benchmarks.some((b) => b.id === overlay);
  $("content").hidden = false;
  await update({ overlay: valid ? overlay : "" });
}

function saveHash() {
  if (!state.bench) return;
  const params = new URLSearchParams({ scale: state.scale });
  if (state.bench.lengths.length > 1) params.set("len", state.bench.length);
  if (state.overlay) params.set("vs", state.overlay);
  const hash = `#/${encodeURIComponent(state.bench.id)}?${params}`;
  if (location.hash !== hash) history.replaceState(null, "", hash);
}

function readHash() {
  const match = location.hash.match(/^#\/([^?]+)(?:\?(.*))?$/);
  if (!match) return null;
  const params = new URLSearchParams(match[2] || "");
  const length = Number(params.get("len")) || null;
  return { id: decodeURIComponent(match[1]), view: { scale: params.get("scale"), overlay: params.get("vs") || "", length } };
}

// --- side panels --------------------------------------------------------------------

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
  if (state.bench) {
    renderLatency(); // the charts' widths changed
    renderPruning();
  }
}

function restorePanels() {
  let hidden = [];
  try {
    hidden = JSON.parse(localStorage.getItem(PANELS_KEY) || "[]");
  } catch {
    hidden = [];
  }
  for (const side of ["left", "right"]) setPanel(side, hidden.includes(side), false);
}

// --- keys ---------------------------------------------------------------------------

function onKey(event) {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.target.closest("input, select, textarea")) return;
  const bench = state.bench;
  if (!bench) return;
  const key = event.key.toLowerCase();
  const ids = state.benchmarks.map((b) => b.id);
  if (key === "g") update({ scale: state.scale === "log" ? "linear" : "log" });
  else if (key === "j" || key === "k") {
    const i = ids.indexOf(bench.id) + (key === "j" ? 1 : -1);
    if (i >= 0 && i < ids.length) openBenchmark(ids[i]);
  } else if (key === "o") {
    const next = ids.find((id) => id !== bench.id);
    update({ overlay: state.overlay || !next ? "" : next });
  } else if (key === "r") togglePanel("left");
  else if (key === "d") togglePanel("right");
  else return;
  event.preventDefault();
}

// --- start --------------------------------------------------------------------------

async function start() {
  restorePanels();
  $("toggle-left").addEventListener("click", () => togglePanel("left"));
  $("toggle-right").addEventListener("click", () => togglePanel("right"));
  $("overlay").addEventListener("change", (event) => update({ overlay: event.target.value }));
  document.addEventListener("keydown", onKey);
  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!state.bench) return;
      renderLatency();
      renderPruning();
    }, 80);
  });
  window.addEventListener("hashchange", () => {
    const wanted = readHash();
    if (wanted && (!state.bench || wanted.id !== state.bench.id)) openBenchmark(wanted.id, wanted.view);
  });

  try {
    state.benchmarks = await getJSON("/api/benchmarks");
  } catch (err) {
    $("run-title").textContent = "No benchmarks";
    setStatus(`Could not list the benchmarks: ${err.message}`);
    return;
  }
  if (!state.benchmarks.length) {
    $("run-title").textContent = "No benchmarks";
    setStatus("No benchmarks found. Run `uv run stratalign benchmark` first.");
    return;
  }
  renderList();
  const wanted = readHash();
  const known = wanted && state.benchmarks.some((b) => b.id === wanted.id);
  await openBenchmark(known ? wanted.id : state.benchmarks[0].id, known ? wanted.view : {});
}

start();
