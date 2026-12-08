"""Reliability diagrams: one small panel per method, for one class of one target."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from evaluation import EvaluationResult, calibration_bins

INK, MUTED, GRID, CURVE = "#262624", "#6b6a65", "#e4e2dc", "#2a78d6"
CALIBRATION_TARGET = "final_third"
CALIBRATION_BINS = 10
MAX_COLUMNS = 4
# A bin's dot area in points²: a floor, plus this much per unit share of all forecasts.
MIN_DOT_AREA = 6
DOT_AREA_PER_SHARE = 300


@dataclass(frozen=True)
class ReliabilityCurve:
    """One method's binned forecasts; bins with ``count == 0`` are not drawn."""

    mean_predicted: NDArray[np.float64]
    observed_rate: NDArray[np.float64]
    count: NDArray[np.int64]


def evaluation_calibration(result: EvaluationResult) -> Figure | None:
    """Each method's reliability diagram at the primary k, for the final-third target; None if the
    run did not forecast it."""

    if CALIBRATION_TARGET not in result.targets:
        return None

    target_result, k = result.targets[CALIBRATION_TARGET], result.config.k
    last_class = len(target_result.target.classes) - 1
    curves = {}
    for method, scored in target_result.by_k[k].items():
        bins = calibration_bins(
            scored.forecasts.probs, scored.forecasts.y, last_class, n_bins=CALIBRATION_BINS
        )
        curves[method] = ReliabilityCurve(bins.mean_predicted, bins.observed_rate, bins.count)

    title = (
        f"Calibration, {target_result.target.name.replace('_', ' ')} (k = {k}). Diagonal = "
        "perfectly calibrated; dot size = number of forecasts in the bin"
    )
    return calibration_figure(curves, title)


def calibration_figure(curves: Mapping[str, ReliabilityCurve], title: str) -> Figure:
    """Small multiples, one reliability diagram per method, in ``curves`` order."""

    methods = list(curves)
    n_cols = min(MAX_COLUMNS, len(methods))
    n_rows = math.ceil(len(methods) / n_cols)

    fig = Figure(figsize=(3.0 * n_cols, 3.1 * n_rows), layout="constrained")
    grid = fig.subplots(n_rows, n_cols, sharex=True, sharey=True, squeeze=False)
    for ax in grid.flat[len(methods) :]:
        ax.set_visible(False)

    for ax, method in zip(grid.flat, methods, strict=False):
        _draw_reliability_diagram(ax, method, curves[method])

    for ax in grid[-1]:
        ax.set_xlabel("forecast P(yes)", color=MUTED, fontsize=8)

    for ax in grid[:, 0]:
        ax.set_ylabel("observed frequency", color=MUTED, fontsize=8)

    fig.suptitle(title, color=INK, fontsize=10, x=0.01, ha="left")
    return fig


def _draw_reliability_diagram(ax: Axes, method: str, curve: ReliabilityCurve) -> None:
    """``method``'s panel: the diagonal, then its filled bins as a line and dots."""

    filled = curve.count > 0
    predicted, observed = curve.mean_predicted[filled], curve.observed_rate[filled]

    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1.5, zorder=1)
    ax.plot(predicted, observed, color=CURVE, linewidth=2, zorder=2)

    # Dot area is proportional to the number of forecasts in the bin, so bins holding
    # one or two forecasts (and their noisy observed rates) read as small.
    ax.scatter(
        predicted,
        observed,
        s=MIN_DOT_AREA + DOT_AREA_PER_SHARE * curve.count[filled] / int(curve.count.sum()),
        color=CURVE,
        edgecolors="white",
        linewidths=1.5,
        zorder=3,
    )

    ax.set_title(method.replace("_", " "), color=INK, fontsize=9, loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(colors=MUTED, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color(GRID)
