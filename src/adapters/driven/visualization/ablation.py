"""The report's figures: accuracy by method, the isolated differences, accuracy against latency,
latency against corpus size, and the hybrid's chosen weights (``stratalign report``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.axis import XAxis, YAxis
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from evaluation import AccuracyLatency, Answer, HybridWeights, LatencyRow, MethodSummary

INK, MUTED, GRID, SURFACE = "#262624", "#6b6a65", "#e4e2dc", "#fcfcfb"
# Categorical slots in a fixed order (validated for colour-vision deficiency, adjacent pairs).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
MARKERS = ("o", "s", "D", "^", "v", "P")
BETTER, WORSE, UNCLEAR = SERIES[0], SERIES[1], MUTED
BASE_RATE = "base_rate"


def _style(ax: Axes, xlabel: str, ylabel: str = "") -> None:
    """Recessive grid, ticks and frame, and the axis labels."""

    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(GRID)

    ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=8)


def _title(fig: Figure, title: str) -> None:
    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")


def _label(method: str) -> str:
    return method.replace("_", " ")


def _plain_ticks(axis: XAxis | YAxis) -> None:
    """Label a log axis at 1, 2 and 5 of each decade, in plain numbers rather than powers of ten."""

    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.set_minor_formatter(NullFormatter())


def gain_figure(summaries: Sequence[MethodSummary]) -> Figure:
    """Each method's Brier gain over the base rate, per target (dots) and averaged (bar),
    best at the top."""

    methods = sorted((s for s in summaries if s.method != BASE_RATE), key=lambda s: s.brier_gain)
    base = next(s for s in summaries if s.method == BASE_RATE)
    rows = np.arange(len(methods))

    fig = Figure(figsize=(7.5, 0.45 * len(methods) + 1.6), layout="constrained")
    ax = fig.subplots()
    ax.barh(rows, [s.brier_gain for s in methods], height=0.55, color=GRID, zorder=1)
    for slot, target in enumerate(base.brier):
        gains = [base.brier[target] - s.brier[target] for s in methods]
        colour, marker = SERIES[slot], MARKERS[slot]
        ax.scatter(gains, rows, s=40, color=colour, marker=marker, label=_label(target), zorder=3)

    labels = [f"{_label(s.method)}  ({s.brier_gain:+.3f})" for s in methods]
    ax.set_yticks(rows, labels, color=INK, fontsize=9)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    _style(ax, "Brier gain over the base rate (higher is better); bar = mean of targets")
    _title(fig, "Accuracy by method (k = 20, leave one match out)")
    return fig


def differences_figure(answered: Sequence[Answer]) -> Figure:
    """Each question's paired Brier difference per target, with its 95% interval: a forest
    plot, left of zero meaning the method beats its baseline."""

    fig = Figure(figsize=(7.5, 0.32 * len(answered) + 1.8), layout="constrained")
    ax = fig.subplots()
    labels = []
    for row, answer in enumerate(reversed(answered)):
        comparison = answer.comparison
        colour = {"better": BETTER, "worse": WORSE}.get(comparison.verdict, UNCLEAR)
        ax.plot([comparison.ci_low, comparison.ci_high], [row, row], color=colour, linewidth=2)
        ax.scatter([comparison.mean_diff], [row], s=36, color=colour, zorder=3)
        method, baseline = _label(comparison.method), _label(comparison.baseline)
        labels.append(f"{method} vs {baseline}: {_label(comparison.target)}")

    ax.set_yticks(range(len(labels)), labels, color=INK, fontsize=8)
    ax.axvline(0, color=MUTED, linewidth=1)

    _style(ax, "Brier difference, method minus baseline (95% bootstrap CI); below 0 = better")
    _title(fig, "What each difference between methods does to accuracy")
    return fig


def accuracy_latency_figure(points: Sequence[AccuracyLatency]) -> Figure:
    """Brier gain over the base rate against median query latency, one labelled dot per method."""

    fig = Figure(figsize=(6.5, 4.2), layout="constrained")
    ax = fig.subplots()
    for point in points:
        where = (point.latency_ms_median, point.brier_gain)
        ax.scatter(*where, s=48, color=SERIES[0], zorder=3)
        label = _label(point.method)
        ax.annotate(label, where, xytext=(6, 2), textcoords="offset points", fontsize=8)

    ax.set_xscale("log")
    _plain_ticks(ax.xaxis)
    size = points[0].size if points else 0
    latency = f"median query latency, ms (exact index, {size:,} situations, log scale)"

    _style(ax, latency, "mean Brier gain over the base rate")
    _title(fig, "Accuracy against latency")
    return fig


def latency_scaling_figure(rows: Sequence[LatencyRow]) -> Figure:
    """Median query latency against corpus size, one line per method, labelled at its end."""

    by_method: dict[str, list[LatencyRow]] = {}
    for row in sorted(rows, key=lambda r: r.size):
        by_method.setdefault(row.method, []).append(row)

    fig = Figure(figsize=(6.5, 4.2), layout="constrained")
    ax = fig.subplots()
    for slot, (method, points) in enumerate(by_method.items()):
        sizes = [p.size for p in points]
        latencies = [p.latency_ms_median for p in points]
        colour, marker = SERIES[slot % len(SERIES)], MARKERS[slot % len(MARKERS)]
        ax.plot(sizes, latencies, color=colour, marker=marker, linewidth=2, label=_label(method))

    ax.set_xscale("log")
    ax.set_yscale("log")
    _plain_ticks(ax.yaxis)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    size = "situations in the index (log scale; augmented beyond the real corpus)"

    _style(ax, size, "median query latency, ms (log scale)")
    _title(fig, "Exact search latency as the corpus grows")
    return fig


def hybrid_weights_figure(weights: HybridWeights) -> Figure:
    """How many held-out matches chose each end-state weight, beside each weight's mean
    validation Brier score."""

    tried = list(weights.validation_brier)
    fig = Figure(figsize=(8.5, 3.4), layout="constrained")
    chosen_ax, score_ax = fig.subplots(1, 2)

    chosen_ax.bar(tried, [weights.chosen.get(w, 0) for w in tried], width=0.07, color=SERIES[0])
    chosen_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    weight = "end-state weight (0 = all DTW, 1 = all end state)"
    _style(chosen_ax, weight, "held-out matches that chose it")

    scores = list(weights.validation_brier.values())
    score_ax.plot(tried, scores, color=SERIES[0], linewidth=2, marker="o")
    _style(score_ax, "end-state weight", "mean validation Brier (training matches)")

    _title(fig, "The hybrid's weight, chosen on each fold's training matches")
    return fig


def report_figures(
    summaries: Sequence[MethodSummary],
    answered: Sequence[Answer],
    points: Sequence[AccuracyLatency],
    latencies: Sequence[LatencyRow],
    weights: HybridWeights | None,
) -> Mapping[str, Figure]:
    """Every figure the data allows, by file stem."""

    figures = {"accuracy_by_method": gain_figure(summaries)}
    if answered:
        figures["isolated_differences"] = differences_figure(answered)

    if points:
        figures["accuracy_vs_latency"] = accuracy_latency_figure(points)

    if latencies:
        figures["latency_vs_corpus_size"] = latency_scaling_figure(latencies)

    if weights is not None:
        figures["hybrid_weights"] = hybrid_weights_figure(weights)

    return figures
