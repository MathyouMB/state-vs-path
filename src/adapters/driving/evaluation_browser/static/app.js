// Evaluation browser: read the results of `stratalign evaluate`, one run at a time.
//
// The server (server.py) lists the evaluations (one timestamped folder per
// `stratalign evaluate`, newest first, each with its evaluation.json) and their runs (the
// run on every chosen dataset, and D8's rerun without SoccerTrack). It sends each run's
// scores.csv, comparisons.csv and run.json as JSON, with numbers already parsed. Scores are mean Brier score and log-loss, so lower is better; a
// comparison is the mean difference (method minus baseline) with a 95% bootstrap interval.
"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const PANELS_KEY = "evaluation-browser-panels";
const BASE_RATE = "base_rate";
const METRICS = [
  { id: "brier", label: "Brier", long: "Brier score" },
  { id: "log_loss", label: "Log-loss", long: "log-loss" },
];
const TARGET_NAMES = {
  next_action: "Next action",
  possession_end: "Possession end",
  final_third: "Final third",
};
const METHOD_NAMES = {
  base_rate: "Base rate",
  ball: "Ball only",
  multi_agent: "Multi-agent",
  interaction: "Interaction",
  interaction_no_pressure: "Interaction − pressure",
  interaction_no_support: "Interaction − support",
  interaction_no_closing_speed: "Interaction − closing speed",
  end_state: "End state",
  end_state_per_fold: "End state (per-fold scales)",
  end_state_dtw: "End-state DTW",
  end_state_hybrid: "End-state hybrid",
  play2vec: "play2vec",
  gradient_boosting: "Gradient boosting",
};
const DATASET_NAMES = { metrica: "Metrica", idsse: "IDSSE", pff: "PFF", soccertrack: "SoccerTrack" };
const SERIES_SLOTS = 8; // --s1 .. --s8 in style.css

const $ = (id) => document.getElementById(id);

const state = {
  evaluations: [], // the listing from /api/evaluations, newest first
  runs: [], // every evaluation's runs, flattened, each with .evaluation (its evaluation)
  cache: new Map(), // run id -> run data (or a Promise while loading)
  run: null, // the open run's data, with derived fields (see prepare)
  target: null,
  metric: "brier",
  k: null, // the k shown in the table
  overlay: "", // another run's id, or ""
  hidden: new Set(), // methods hidden in the line chart
  focus: null, // the method hovered in the legend
};

// --- helpers ------------------------------------------------------------------------

function settingText(value) {
  if (Array.isArray(value)) return value.join(", ") || "–";
  if (value === null) return "–";
  if (typeof value !== "object") return String(value);
  return Object.entries(value).map(([name, setting]) => `${name} ${setting}`).join(", ") || "–";
}

const humanize = (s) => s.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const targetName = (t) => TARGET_NAMES[t] || humanize(t);
const methodName = (m) => METHOD_NAMES[m] || m.replace(/_/g, " ");
const datasetName = (d) => DATASET_NAMES[d] || d;
const metricInfo = (id) => METRICS.find((m) => m.id === id) || { id, label: humanize(id), long: id };

function num(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return value.toFixed(digits).replace("-", "−");
}
function signed(value, digits = 4) {
  if (value === null || value === undefined) return "–";
  return (value > 0 ? "+" : "") + num(value, digits);
}
const count = (n) => (n === null || n === undefined ? "–" : n.toLocaleString("en-US"));

function duration(seconds) {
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

const STATUS_NAMES = { running: "Running", complete: "Complete", failed: "Failed", interrupted: "Interrupted" };

// A run's name with its evaluation's, when there is more than one evaluation to tell apart.
function fullLabel(run) {
  const evaluation = run.evaluation && (run.evaluation.label || run.evaluation.id);
  return state.evaluations.length > 1 && evaluation ? `${evaluation} · ${run.label}` : run.label;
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

function icon(path) {
  const node = svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
  node.innerHTML = path;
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

// "Nice" axis ticks covering [lo, hi].
function ticks(lo, hi, wanted = 5) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / wanted;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((f) => f * power).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(12));
  return { values: out, step };
}
const tickDigits = (step) => Math.max(0, -Math.floor(Math.log10(step) + 1e-9));

// --- a run's data -------------------------------------------------------------------

function prepare(data) {
  const config = (data.record && data.record.config) || {};
  const scoreMethods = [...new Set(data.scores.map((r) => r.method))];
  const listed = config.methods ? [...config.methods, ...(config.classifiers || [])] : scoreMethods;
  const methods = listed.filter((m) => m !== BASE_RATE && scoreMethods.includes(m));
  const targets = config.targets || [...new Set(data.scores.map((r) => r.target))];
  const kGrid = [...new Set(data.scores.map((r) => r.k).filter((k) => k !== null))].sort((a, b) => a - b);
  const primaryK = kGrid.includes(config.k) ? config.k : kGrid[Math.floor((kGrid.length - 1) / 2)];

  const scores = new Map(); // "target|method|k" -> row (the base rate's k is null)
  for (const row of data.scores) {
    const key = `${row.target}|${row.method}|${row.method === BASE_RATE ? "" : row.k}`;
    if (!scores.has(key)) scores.set(key, row);
  }
  return { ...data, config, methods, targets, kGrid, primaryK, scores };
}

function score(run, target, method, k, metric) {
  const row = run.scores.get(`${target}|${method}|${method === BASE_RATE ? "" : k}`);
  return row ? row[metric] : null;
}

function comparisonsFor(run, target, metric) {
  return run.comparisons.filter((c) => c.target === target && c.metric === metric);
}

function colorOf(method) {
  const index = state.run.methods.indexOf(method);
  return index >= 0 && index < SERIES_SLOTS ? `var(--s${index + 1})` : "var(--faint)";
}

async function loadRun(id) {
  if (!state.cache.has(id)) {
    const promise = getJSON(`/api/runs/${encodeURIComponent(id)}`).then((data) => {
      const run = prepare(data);
      state.cache.set(id, run);
      return run;
    });
    promise.catch(() => state.cache.delete(id));
    state.cache.set(id, promise);
  }
  return state.cache.get(id);
}

// --- sidebar ------------------------------------------------------------------------

function runSummary(r) {
  const parts = [];
  if (r.matches) parts.push(`${count(r.matches)} matches`);
  if (r.situations) parts.push(`${count(r.situations)} situations`);
  return parts.join(" · ");
}

function evaluationSummary(e) {
  const parts = [];
  if (e.started_at) parts.push(when(e.started_at));
  if (e.datasets && e.datasets.length) parts.push(`${e.datasets.length} datasets`);
  if (e.methods && e.methods.length) parts.push(`${e.methods.length} methods`);
  return parts.join(" · ");
}

function renderRunList() {
  const nav = $("run-list");
  nav.replaceChildren();
  for (const e of state.evaluations) {
    const group = el("div", "evaluation");
    group.classList.toggle("active", Boolean(state.run && state.run.evaluation && state.run.evaluation.id === e.id));
    const head = el("div", "evaluation-head");
    const title = el("div", "evaluation-title");
    title.append(el("b", "", e.label));
    if (e.status && e.status !== "complete") title.append(el("span", `status-pill ${e.status}`, STATUS_NAMES[e.status] || e.status));
    if (e.dirty) title.append(el("span", "status-pill dirty", "Uncommitted"));
    head.append(title, el("small", "", evaluationSummary(e) || e.id));
    head.title = [e.id, e.commit ? `commit ${e.commit.slice(0, 10)}${e.dirty ? " + uncommitted changes" : ""}` : "", e.error || ""]
      .filter(Boolean)
      .join("\n");
    group.append(head);
    if (!e.runs.length) group.append(el("p", "evaluation-empty", e.status === "running" ? "No run finished yet." : "No results."));
    for (const r of e.runs) {
      const button = el("button", "run");
      button.classList.toggle("active", Boolean(state.run && state.run.id === r.id));
      button.append(el("b", "", r.label), el("small", "", runSummary(r) || r.local_id || r.id));
      if (r.datasets && r.datasets.length) button.title = r.datasets.map(datasetName).join(", ");
      button.addEventListener("click", () => openRun(r.id));
      group.append(button);
    }
    nav.append(group);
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
  const run = state.run;
  $("run-title").textContent = fullLabel(run);
  const chip = $("run-chip");
  const datasets = run.summary.datasets || [];
  chip.textContent = datasets.length ? `${datasets.length} datasets` : "";
  chip.title = datasets.map(datasetName).join(", ");
  chip.hidden = !datasets.length;
  document.title = `${fullLabel(run)} · Evaluation Browser`;
  segmented(
    $("targets"),
    run.targets.map((t) => ({ id: t, label: targetName(t) })),
    state.target,
    (t) => update({ target: t }),
  );
  segmented($("metrics"), METRICS, state.metric, (m) => update({ metric: m }));
}

// --- stat tiles ---------------------------------------------------------------------

function tile(label, value, note, color) {
  const node = el("div", "tile card");
  node.append(el("div", "label", label));
  const big = el("div", color ? "value named" : "value");
  if (color) {
    const swatch = el("span", "swatch");
    swatch.style.setProperty("--c", color);
    big.append(swatch);
  }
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
  const run = state.run;
  const { target, metric } = state;
  const k = run.primaryK;
  const base = score(run, target, BASE_RATE, null, metric);
  const tiles = $("tiles");
  tiles.replaceChildren();

  const baseRow = run.scores.get(`${target}|${BASE_RATE}|`);
  const scored = baseRow ? `${count(baseRow.n)} situations with this label` : "";
  tiles.append(tile(`Base rate, ${metricInfo(metric).label}`, num(base), scored));

  const ranked = run.methods
    .map((m) => ({ m, v: score(run, target, m, k, metric) }))
    .filter((x) => x.v !== null)
    .sort((a, b) => a.v - b.v);
  if (ranked.length) {
    const best = ranked[0];
    tiles.append(
      tile(`Best method at k = ${k}`, [methodName(best.m), num(best.v)], `${signed(best.v - base)} vs base rate`, colorOf(best.m)),
    );
  }

  const comparisons = comparisonsFor(run, target, metric);
  for (const baseline of [...new Set(comparisons.map((c) => c.baseline))]) {
    const group = comparisons.filter((c) => c.baseline === baseline);
    const better = group.filter((c) => c.ci_high < 0).length;
    const worse = group.filter((c) => c.ci_low > 0).length;
    tiles.append(
      tile(
        `Better than ${baseline === BASE_RATE ? "the base rate" : methodName(baseline)}`,
        [String(better), `of ${group.length}`],
        `interval below zero${worse ? ` · ${worse} worse` : ""}`,
      ),
    );
  }
}

// --- score by k ---------------------------------------------------------------------

function renderLegend() {
  const legend = $("legend");
  legend.replaceChildren();
  for (const m of state.run.methods) {
    const button = el("button", "legend-item");
    button.style.setProperty("--c", colorOf(m));
    button.classList.toggle("off", state.hidden.has(m));
    button.setAttribute("aria-pressed", String(!state.hidden.has(m)));
    button.append(el("i"), methodName(m));
    button.addEventListener("click", () => {
      if (state.hidden.has(m)) state.hidden.delete(m);
      else state.hidden.add(m);
      renderLegend();
      renderChart();
    });
    button.addEventListener("mouseenter", () => setFocus(m));
    button.addEventListener("mouseleave", () => setFocus(null));
    legend.append(button);
  }
  const base = el("span", "legend-item");
  base.style.setProperty("--c", "var(--baseline)");
  const line = el("i", "dashed");
  base.append(line, "Base rate");
  base.style.cursor = "default";
  legend.append(base);
}

function setFocus(method) {
  state.focus = method;
  for (const group of $("by-k").querySelectorAll(".series")) {
    group.classList.toggle("dim", method !== null && group.dataset.method !== method);
    group.classList.toggle("focus", method !== null && group.dataset.method === method);
  }
}

function renderChart() {
  const run = state.run;
  const { target, metric } = state;
  const chart = $("by-k");
  chart.replaceChildren();
  $("tooltip").hidden = true;
  const width = chart.clientWidth || 600;
  const height = chart.clientHeight || 300;
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const m = { left: 58, right: 24, top: 22, bottom: 34 };
  const ks = run.kGrid;
  const visible = run.methods.filter((method) => !state.hidden.has(method));
  const base = score(run, target, BASE_RATE, null, metric);

  const values = [base];
  for (const method of visible) for (const k of ks) values.push(score(run, target, method, k, metric));
  const finite = values.filter((v) => v !== null);
  if (!finite.length || !ks.length) return;
  let lo = Math.min(...finite);
  let hi = Math.max(...finite);
  const pad = (hi - lo || Math.abs(hi) * 0.05 || 0.01) * 0.08;
  lo -= pad;
  hi += pad;
  const { values: yTicks, step } = ticks(lo, hi, 5);
  const digits = tickDigits(step);

  const xAt = (i) => m.left + (ks.length === 1 ? 0.5 : i / (ks.length - 1)) * (width - m.left - m.right);
  const yAt = (v) => m.top + ((hi - v) / (hi - lo)) * (height - m.top - m.bottom);

  // the primary k, where the comparisons are made
  const pi = ks.indexOf(run.primaryK);
  if (pi >= 0) {
    svg("rect", { class: "primary-band", x: xAt(pi) - 22, y: m.top - 6, width: 44, height: height - m.top - m.bottom + 6, rx: 8 }, chart);
    svg("text", { class: "primary-label", x: xAt(pi), y: m.top - 10, "text-anchor": "middle" }, chart).textContent = "primary";
  }

  const grid = svg("g", { class: "grid" }, chart);
  for (const v of yTicks) {
    if (v < lo || v > hi) continue;
    svg("line", { x1: m.left, x2: width - m.right, y1: yAt(v), y2: yAt(v) }, grid);
    svg("text", { x: m.left - 8, y: yAt(v) + 4, "text-anchor": "end" }, chart).textContent = num(v, digits);
  }
  svg("line", { class: "axis", x1: m.left, x2: width - m.right, y1: height - m.bottom, y2: height - m.bottom }, chart);
  ks.forEach((k, i) => {
    svg("text", { x: xAt(i), y: height - m.bottom + 17, "text-anchor": "middle" }, chart).textContent = `k = ${k}`;
  });

  if (base !== null) {
    svg("line", { class: "baseline-line", x1: m.left, x2: width - m.right, y1: yAt(base), y2: yAt(base) }, chart);
    const above = yAt(base) - m.top > 16;
    svg("text", { class: "baseline-label", x: m.left + 6, y: yAt(base) + (above ? -6 : 14) }, chart).textContent = "Base rate";
  }

  for (const method of visible) {
    const group = svg("g", { class: "series", "data-method": method }, chart);
    const color = colorOf(method);
    const points = ks.map((k, i) => [xAt(i), score(run, target, method, k, metric)]).filter(([, v]) => v !== null);
    svg("path", { d: points.map(([x, v], i) => `${i ? "L" : "M"}${x},${yAt(v)}`).join(" "), style: `stroke:${color}` }, group);
    for (const [x, v] of points) svg("circle", { cx: x, cy: yAt(v), r: 4, style: `fill:${color}` }, group);
  }

  // hover: a crosshair at the nearest k and a tooltip listing every method there
  const crosshair = svg("line", { class: "crosshair", y1: m.top, y2: height - m.bottom, visibility: "hidden" }, chart);
  const hit = svg("rect", { class: "hit", x: 0, y: 0, width, height }, chart);
  hit.addEventListener("mousemove", (event) => {
    const rect = chart.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * width;
    let i = 0;
    ks.forEach((_, j) => {
      if (Math.abs(xAt(j) - x) < Math.abs(xAt(i) - x)) i = j;
    });
    crosshair.setAttribute("x1", xAt(i));
    crosshair.setAttribute("x2", xAt(i));
    crosshair.setAttribute("visibility", "visible");
    showTooltip(ks[i], (xAt(i) / width) * rect.width, rect.width);
  });
  hit.addEventListener("mouseleave", () => {
    crosshair.setAttribute("visibility", "hidden");
    $("tooltip").hidden = true;
  });
  setFocus(state.focus);
}

function showTooltip(k, x, chartWidth) {
  const run = state.run;
  const { target, metric } = state;
  const tip = $("tooltip");
  tip.replaceChildren();
  tip.append(el("h4", "", `k = ${k}${k === run.primaryK ? " (primary)" : ""} · ${metricInfo(metric).label}`));
  const list = el("ol");
  const rows = run.methods
    .filter((m) => !state.hidden.has(m))
    .map((m) => ({ m, v: score(run, target, m, k, metric) }))
    .filter((r) => r.v !== null);
  rows.push({ m: BASE_RATE, v: score(run, target, BASE_RATE, null, metric) });
  rows.sort((a, b) => a.v - b.v);
  for (const { m, v } of rows) {
    const li = el("li", m === BASE_RATE ? "base" : "");
    const name = el("span");
    const swatch = el("span", "swatch");
    swatch.style.setProperty("--c", m === BASE_RATE ? "var(--baseline)" : colorOf(m));
    name.append(swatch, methodName(m));
    li.append(name, el("span", "", num(v)));
    list.append(li);
  }
  tip.append(list);
  tip.hidden = false;
  const tipWidth = tip.offsetWidth;
  const left = x + 14 + tipWidth > chartWidth ? x - 14 - tipWidth : x + 14;
  tip.style.left = `${Math.max(0, left)}px`;
  tip.style.top = "8px";
}

// --- scores table -------------------------------------------------------------------

function renderTable() {
  const run = state.run;
  const { target, metric, k } = state;
  $("table-k").textContent = k;
  segmented(
    $("k-picker"),
    run.kGrid.map((value) => ({ id: value, label: value === run.primaryK ? `${value} ★` : String(value) })),
    k,
    (value) => update({ k: value }),
  );
  $("delta-head").textContent = `${metricInfo(metric).label} vs base rate`;
  const metricColumn = metric === "brier" ? 2 : 3;
  for (const [i, th] of [...document.querySelectorAll(".scores th")].entries()) {
    th.classList.toggle("selected", i === metricColumn);
  }

  const base = score(run, target, BASE_RATE, null, metric);
  const rows = [...run.methods, BASE_RATE]
    .map((m) => ({
      m,
      brier: score(run, target, m, k, "brier"),
      log_loss: score(run, target, m, k, "log_loss"),
    }))
    .filter((r) => r[metric] !== null)
    .sort((a, b) => a[metric] - b[metric]);

  const body = $("score-rows");
  body.replaceChildren();
  rows.forEach((r, i) => {
    const tr = el("tr", r.m === BASE_RATE ? "base" : i === 0 ? "best" : "");
    const name = el("td");
    const swatch = el("span", "swatch");
    swatch.style.setProperty("--c", r.m === BASE_RATE ? "var(--baseline)" : colorOf(r.m));
    name.append(swatch, methodName(r.m));
    const brier = el("td", `num${metric === "brier" ? " selected" : ""}`, num(r.brier));
    const logLoss = el("td", `num${metric === "log_loss" ? " selected" : ""}`, num(r.log_loss));
    const delta = el("td", "num", r.m === BASE_RATE ? "–" : signed(r[metric] - base));
    tr.append(el("td", "", String(i + 1)), name, brier, logLoss, delta);
    body.append(tr);
  });
}

// --- planned comparisons ------------------------------------------------------------

const CHECK = '<path d="M5 12.5l4.5 4.5L19 7.5"/>';
const CROSS = '<path d="M7 7l10 10M17 7 7 17"/>';
const DASH = '<path d="M7 12h10"/>';

function verdict(c) {
  if (c.ci_high < 0) return { cls: "better", text: "Better", path: CHECK };
  if (c.ci_low > 0) return { cls: "worse", text: "Worse", path: CROSS };
  return { cls: "unclear", text: "Inconclusive", path: DASH };
}

function interval(c) {
  return `[${num(c.ci_low)}, ${num(c.ci_high)}]`;
}

function renderOverlayPicker() {
  const select = $("overlay");
  select.replaceChildren(new Option("None", ""));
  for (const e of state.evaluations) {
    const runs = e.runs.filter((r) => r.id !== state.run.id);
    if (!runs.length) continue;
    const group = document.createElement("optgroup");
    group.label = e.label;
    for (const r of runs) group.append(new Option(r.label, r.id));
    select.append(group);
  }
  select.value = state.overlay;
  $("overlay-field").hidden = state.runs.length < 2;
}

async function renderComparisons() {
  const run = state.run;
  const { target, metric } = state;
  const comparisons = comparisonsFor(run, target, metric);
  const resamples = run.config.bootstrap_resamples;
  $("comparisons-sub").textContent =
    `Mean difference in ${metricInfo(metric).long}, method − baseline, at k = ${run.primaryK}` +
    (resamples ? ` (${count(resamples)} bootstrap resamples)` : "") +
    ". Left of zero, the method scores better.";

  let other = null;
  if (state.overlay) {
    try {
      other = await loadRun(state.overlay);
    } catch (err) {
      setStatus(`Could not load the overlay run: ${err.message}`);
    }
    if (state.run !== run || state.target !== target || state.metric !== metric) return; // superseded
  }
  const otherOf = (c) =>
    other && other.comparisons.find((o) => o.target === c.target && o.metric === c.metric && o.method === c.method && o.baseline === c.baseline);

  const key = $("overlay-key");
  key.hidden = !other;
  if (other) {
    key.innerHTML = "";
    const solid = el("span");
    solid.innerHTML = '<svg viewBox="0 0 26 10"><line x1="1" x2="25" y1="5" y2="5"/><circle cx="13" cy="5" r="4"/></svg>';
    solid.append(fullLabel(run));
    const hollow = el("span");
    hollow.innerHTML = '<svg viewBox="0 0 26 10"><line class="other" x1="1" x2="25" y1="5" y2="5"/><circle class="other" cx="13" cy="5" r="3.5"/></svg>';
    hollow.append(fullLabel(other));
    key.append(solid, hollow);
  }

  const forest = $("forest");
  forest.replaceChildren();
  if (!comparisons.length) {
    forest.append(el("p", "sub", "No planned comparisons for this target and metric."));
    return;
  }
  for (const baseline of [...new Set(comparisons.map((c) => c.baseline))]) {
    const group = comparisons.filter((c) => c.baseline === baseline);
    const section = el("div", "forest-group");
    section.append(el("h3", "", baseline === BASE_RATE ? "Against the base rate" : `Against ${methodName(baseline)}`));

    const ends = [0];
    for (const c of group) {
      ends.push(c.ci_low, c.ci_high);
      const o = otherOf(c);
      if (o) ends.push(o.ci_low, o.ci_high);
    }
    let lo = Math.min(...ends);
    let hi = Math.max(...ends);
    const pad = (hi - lo || 0.001) * 0.06;
    lo -= pad;
    hi += pad;
    const xAt = (v) => ((v - lo) / (hi - lo)) * 100; // percent of the plot width

    for (const c of group) {
      const o = otherOf(c);
      const row = el("div", "forest-row");
      row.style.setProperty("--c", colorOf(c.method));
      const name = el("div", "name");
      const swatch = el("span", "swatch");
      name.append(swatch, methodName(c.method));
      name.title = `${methodName(c.method)} − ${methodName(baseline)}`;

      const plot = svg("svg", { preserveAspectRatio: "none" });
      const y = o ? 9 : 13;
      svg("line", { class: "zero", x1: `${xAt(0)}%`, x2: `${xAt(0)}%`, y1: 0, y2: 26 }, plot);
      svg("line", { class: "ci", x1: `${xAt(c.ci_low)}%`, x2: `${xAt(c.ci_high)}%`, y1: y, y2: y }, plot);
      svg("circle", { class: "mean", cx: `${xAt(c.mean_diff)}%`, cy: y, r: 5 }, plot);
      if (o) {
        svg("line", { class: "ci other", x1: `${xAt(o.ci_low)}%`, x2: `${xAt(o.ci_high)}%`, y1: 19, y2: 19 }, plot);
        svg("circle", { class: "mean other", cx: `${xAt(o.mean_diff)}%`, cy: 19, r: 3.5 }, plot);
      }

      const numbers = el("div", "numbers");
      numbers.append(el("b", "", signed(c.mean_diff)), el("small", "", interval(c)));
      const v = verdict(c);
      const pill = el("span", `verdict ${v.cls}`);
      pill.append(icon(v.path), v.text);
      row.title = `${fullLabel(run)}: ${signed(c.mean_diff)} ${interval(c)}`;
      if (o) {
        const ov = verdict(o);
        row.title += `\n${fullLabel(other)}: ${signed(o.mean_diff)} ${interval(o)} (${ov.text.toLowerCase()})`;
        if (ov.cls !== v.cls) pill.title = `${ov.text} in ${fullLabel(other)}`;
      }
      row.append(name, plot, numbers, pill);
      section.append(row);
    }

    const axis = el("div", "forest-axis");
    const axisSvg = svg("svg");
    const { values, step } = ticks(lo, hi, window.innerWidth < 760 ? 2 : 4); // fewer when narrow
    const digits = tickDigits(step);
    for (const t of values) {
      const anchor = xAt(t) < 4 ? "start" : xAt(t) > 96 ? "end" : "middle";
      svg("text", { x: `${xAt(t)}%`, y: 12, "text-anchor": anchor }, axisSvg).textContent = t === 0 ? "0" : signed(t, digits);
    }
    axis.append(el("div"), axisSvg, el("div"), el("div"));
    section.append(axis);
    forest.append(section);
  }
}

// --- calibration --------------------------------------------------------------------

function renderCalibration() {
  const run = state.run;
  $("calibration-card").hidden = !run.calibration;
  if (!run.calibration) return;
  const url = `/api/runs/${encodeURIComponent(run.id)}/calibration.png`;
  if ($("calibration").getAttribute("src") !== url) $("calibration").src = url;
  $("calibration-link").href = url;
}

// --- run details --------------------------------------------------------------------

function section(title) {
  const fragment = document.createDocumentFragment();
  fragment.append(el("h3", "", title));
  return fragment;
}

function barList(items, max) {
  const list = el("ul", "bars");
  for (const item of items) {
    const li = el("li");
    li.append(el("span", "label", item.label), el("span", "value", item.value));
    const track = el("span", "track");
    const fill = el("span", item.color ? "fill series" : "fill");
    fill.style.width = `${Math.max(1.5, (100 * item.amount) / (max || 1))}%`;
    if (item.color) fill.style.setProperty("--c", item.color);
    track.append(fill);
    li.append(track);
    if (item.detail) li.append(el("span", "detail", item.detail));
    list.append(li);
  }
  return list;
}

function renderEvaluation(body) {
  const evaluation = state.run.evaluation;
  const record = evaluation && evaluation.record;
  if (!record) return;
  const s = section("Evaluation");
  const list = el("dl", "kv");
  const add = (name, value, cls = "text") => {
    if (value === null || value === undefined || value === "") return;
    list.append(el("dt", "", name), el("dd", cls, String(value)));
  };
  add("Name", record.name);
  add("Folder", evaluation.id);
  add("Status", STATUS_NAMES[record.status] || record.status);
  add("Started", when(record.started_at));
  add("Finished", when(record.finished_at));
  if (record.duration_seconds !== null && record.duration_seconds !== undefined) add("Took", duration(record.duration_seconds));
  if (record.git) {
    add("Commit", `${(record.git.commit || "").slice(0, 10)}${record.git.branch ? ` (${record.git.branch})` : ""}`);
    if (record.git.dirty) add("Working tree", "uncommitted changes");
  }
  const versions = Object.entries(record.versions || {}).filter(([, v]) => v);
  if (versions.length) add("Versions", versions.map(([k, v]) => `${k} ${v}`).join(", "));
  add("Error", record.error);
  s.append(list);
  if (record.command) s.append(el("div", "path", record.command));
  body.append(s);
}

function renderDetails() {
  const run = state.run;
  const body = $("details-body");
  body.replaceChildren();
  renderEvaluation(body);
  const record = run.record;
  if (!record) {
    body.append(el("p", "path", "This run has no run.json."));
    return;
  }
  const corpus = record.corpus || {};

  const matches = corpus.matches || {};
  const bySituation = corpus.situations_by_dataset || {};
  const datasets = Object.keys(matches);
  if (datasets.length) {
    const s = section("Corpus");
    const total = corpus.situations || datasets.reduce((sum, d) => sum + (bySituation[d] || 0), 0);
    s.append(
      barList(
        datasets.map((d) => ({
          label: datasetName(d),
          value: count(bySituation[d]),
          amount: bySituation[d] || 0,
          detail: `${matches[d].length} matches · ${total ? Math.round((100 * (bySituation[d] || 0)) / total) : 0}% of situations`,
        })),
        Math.max(...datasets.map((d) => bySituation[d] || 0)),
      ),
    );
    s.append(el("div", "total", `${count(run.summary.matches)} matches · ${count(total)} situations`));
    body.append(s);
  }

  const excluded = Object.entries(corpus.excluded || {}).sort((a, b) => b[1] - a[1]);
  if (excluded.length) {
    const s = section("Situations left out");
    const list = el("dl", "kv");
    for (const [reason, n] of excluded) {
      list.append(el("dt", "", reason.replace(/^rejected by extraction: /, "extraction: ").replace(/_/g, " ")), el("dd", "", count(n)));
    }
    s.append(list);
    body.append(s);
  }

  const config = record.config || {};
  const settings = Object.entries(config).filter(([name]) => !["methods", "targets"].includes(name));
  if (settings.length) {
    const s = section("Settings");
    const list = el("dl", "kv");
    for (const [name, value] of settings) {
      const text = settingText(value);
      const dd = el("dd", typeof value === "number" ? "" : "text", text);
      list.append(el("dt", "", humanize(name)), dd);
    }
    s.append(list);
    body.append(s);
  }

  const timing = [...Object.entries(record.ranking_seconds || {}), ...Object.entries(record.classifier_seconds || {})];
  if (timing.length) {
    const s = section(record.classifier_seconds && Object.keys(record.classifier_seconds).length ? "Ranking and fitting time" : "Ranking time");
    s.append(
      barList(
        timing.map(([m, seconds]) => ({ label: methodName(m), value: duration(seconds), amount: seconds, color: colorOf(m) })),
        Math.max(...timing.map(([, seconds]) => seconds)),
      ),
    );
    const total = timing.reduce((sum, [, seconds]) => sum + seconds, 0);
    s.append(el("div", "total", `${duration(total)} in all${config.workers ? `, on ${config.workers} workers` : ""}`));
    body.append(s);
  }

  const s = section("Files");
  s.append(el("div", "path", run.path));
  body.append(s);
}

// --- state, address bar, opening runs -----------------------------------------------

function render() {
  renderRunList();
  renderHeader();
  renderTiles();
  renderLegend();
  renderChart();
  renderTable();
  renderOverlayPicker();
  renderComparisons();
  renderCalibration();
  renderDetails();
  saveHash();
}

// Change the view (target, metric, k, overlay) of the open run.
function update(changes) {
  Object.assign(state, changes);
  render();
}

async function openRun(id, view = {}) {
  setStatus("");
  let run;
  try {
    run = await loadRun(id);
  } catch (err) {
    setStatus(`Could not load ${id}: ${err.message}`);
    return;
  }
  const previous = state.run;
  state.run = run;
  // keep the view when switching runs, as far as the new run allows
  const target = view.target || state.target;
  state.target = run.targets.includes(target) ? target : run.targets[0];
  const metric = view.metric || state.metric;
  state.metric = METRICS.some((m) => m.id === metric) ? metric : "brier";
  const k = view.k !== undefined ? view.k : previous ? state.k : run.primaryK;
  state.k = run.kGrid.includes(k) ? k : run.primaryK;
  const overlay = view.overlay !== undefined ? view.overlay : state.overlay;
  state.overlay = overlay && overlay !== id && state.runs.some((r) => r.id === overlay) ? overlay : "";
  $("content").hidden = false;
  render();
}

function saveHash() {
  if (!state.run) return;
  const params = new URLSearchParams({ target: state.target, metric: state.metric, k: state.k });
  if (state.overlay) params.set("vs", state.overlay);
  const hash = `#/${encodeURIComponent(state.run.id)}?${params}`;
  if (location.hash !== hash) history.replaceState(null, "", hash);
}

function readHash() {
  const match = location.hash.match(/^#\/([^?]+)(?:\?(.*))?$/);
  if (!match) return null;
  const params = new URLSearchParams(match[2] || "");
  const view = {};
  if (params.get("target")) view.target = params.get("target");
  if (params.get("metric")) view.metric = params.get("metric");
  if (params.get("k")) view.k = Number(params.get("k"));
  view.overlay = params.get("vs") || "";
  return { id: decodeURIComponent(match[1]), view };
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
  if (state.run) renderChart(); // the chart's width changed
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

function step(list, current, direction) {
  const i = list.indexOf(current);
  return list[Math.min(list.length - 1, Math.max(0, i + direction))];
}

function onKey(event) {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.target.closest("input, select, textarea")) return;
  const run = state.run;
  if (!run) return;
  const key = event.key.toLowerCase();
  const digit = Number(event.key);
  if (Number.isInteger(digit) && digit >= 1 && digit <= run.targets.length) update({ target: run.targets[digit - 1] });
  else if (key === "b") update({ metric: "brier" });
  else if (key === "l") update({ metric: "log_loss" });
  else if (key === "[") update({ k: step(run.kGrid, state.k, -1) });
  else if (key === "]") update({ k: step(run.kGrid, state.k, 1) });
  else if (key === "j" || key === "k") {
    const ids = state.runs.map((r) => r.id);
    const next = step(ids, run.id, key === "j" ? 1 : -1);
    if (next !== run.id) openRun(next);
  } else if (key === "o") {
    const sameEvaluation = state.runs.find((r) => r.id !== run.id && r.evaluation === run.evaluation.id);
    const other = sameEvaluation || state.runs.find((r) => r.id !== run.id);
    update({ overlay: state.overlay || !other ? "" : other.id });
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
      if (!state.run) return;
      renderChart();
      renderComparisons();
    }, 80);
  });
  window.addEventListener("hashchange", () => {
    const wanted = readHash();
    if (wanted && (!state.run || wanted.id !== state.run.id)) openRun(wanted.id, wanted.view);
  });

  try {
    state.evaluations = await getJSON("/api/evaluations");
  } catch (err) {
    $("run-title").textContent = "No results";
    setStatus(`Could not list the evaluations: ${err.message}`);
    return;
  }
  state.runs = state.evaluations.flatMap((e) => e.runs.map((r) => ({ ...r, evaluation: e.id })));
  if (!state.runs.length) {
    $("run-title").textContent = "No results";
    setStatus("No evaluation runs found. Run `uv run stratalign evaluate` first.");
    return;
  }
  renderRunList();
  const wanted = readHash();
  const known = wanted && state.runs.some((r) => r.id === wanted.id);
  await openRun(known ? wanted.id : state.runs[0].id, known ? wanted.view : {});
}

start();
