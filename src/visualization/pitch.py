"""Matplotlib pitch plots for situations and their retrieved precedents.

Coordinates are centre-origin metres on a 105 x 68 m pitch, y pointing up
(the convention used by dataset_loaders). Uses matplotlib.figure.Figure
directly, so no GUI backend is needed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle
from numpy.typing import NDArray

from segmentation.situations import PREFIX_SECONDS, SituationWindow
from soccer_situation_domain.pitch import GOAL_WIDTH_M, PITCH_LENGTH_M, PITCH_WIDTH_M
from soccer_situation_domain.tracking import TrackingSequence

MARGIN = 4.0
X_LIMITS = (-PITCH_LENGTH_M / 2 - MARGIN, PITCH_LENGTH_M / 2 + MARGIN)
Y_LIMITS = (-PITCH_WIDTH_M / 2 - MARGIN, PITCH_WIDTH_M / 2 + MARGIN)

# Markings in metres, from the IFAB Laws of the Game (Law 1).
CENTRE_CIRCLE_RADIUS = 9.15
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
GOAL_DEPTH = 2.0  # how far behind the goal line the goal is drawn; the Laws set none
PENALTY_SPOT_DISTANCE = 11.0
PENALTY_ARC_RADIUS = 9.15
PENALTY_ARC_HALF_ANGLE_DEGREES = 53  # where the arc meets the penalty area's edge

RETRIEVAL_GRID = (2, 2)
MAX_RETRIEVAL_NEIGHBOURS = RETRIEVAL_GRID[0] * RETRIEVAL_GRID[1] - 1  # the query takes one panel
MAX_NEIGHBOURS_PER_ROW = 3

PITCH_COLOUR = "#f4f7f2"
LINE_COLOUR = "#9aa59a"
OBSERVED_COLOUR = "#1f5fbf"  # observed prefix (used for similarity)
FUTURE_COLOUR = "#e0761b"  # continuation (never used for similarity)
HOME_COLOUR = "#d43d51"
AWAY_COLOUR = "#3a3a3a"

# Line widths and the players' transparency, shared by the panels and the legend.
PITCH_LINE_WIDTH = 1.0
OBSERVED_LINE_WIDTH = 2.2
FUTURE_LINE_WIDTH = 1.8
PLAYER_ALPHA = 0.45

# Every pitch marking is an outline, under the play.
MARKING_STYLE: Mapping[str, Any] = {
    "color": LINE_COLOUR,
    "linewidth": PITCH_LINE_WIDTH,
    "fill": False,
    "zorder": 1,
}

PANEL_TITLE_FONT_SIZE = 9.5
NEIGHBOUR_TITLE_FONT_SIZE = 8.5  # the smaller panels of comparison_figure
LEGEND_FONT_SIZE = 9
FIGURE_TITLE_FONT_SIZE = 13


@dataclass(frozen=True)
class PanelSpec:
    window: SituationWindow
    label: str  # e.g. "Query" or "#1"
    distance: float | None = None
    score_format: str = "DTW {:.2f} m/frame"  # how `distance` is shown in the title


def draw_pitch(ax: Axes) -> None:
    """Draw pitch markings and fix limits/aspect so every panel is identical."""

    ax.set_facecolor(PITCH_COLOUR)
    _draw_outline_and_centre(ax)
    for side in (-1, 1):
        _draw_goal_end(ax, side)
    _fit_axes_to_pitch(ax)


def _draw_outline_and_centre(ax: Axes) -> None:
    """The touchlines and goal lines, the halfway line and the centre circle."""

    half_length, half_width = PITCH_LENGTH_M / 2, PITCH_WIDTH_M / 2
    ax.add_patch(
        Rectangle((-half_length, -half_width), PITCH_LENGTH_M, PITCH_WIDTH_M, **MARKING_STYLE)
    )
    ax.plot(
        [0, 0], [-half_width, half_width], color=LINE_COLOUR, linewidth=PITCH_LINE_WIDTH, zorder=1
    )
    ax.add_patch(Circle((0, 0), CENTRE_CIRCLE_RADIUS, **MARKING_STYLE))


def _draw_goal_end(ax: Axes, side: int) -> None:
    """The penalty area, goal area, goal, penalty spot and penalty arc at one end: ``side`` is
    -1 for the end at negative x, 1 for the other."""

    half_length = PITCH_LENGTH_M / 2
    goal_line = side * half_length
    for depth, width in (
        (PENALTY_AREA_DEPTH, PENALTY_AREA_WIDTH),
        (GOAL_AREA_DEPTH, GOAL_AREA_WIDTH),
    ):
        inner_x = goal_line - side * depth
        ax.add_patch(
            Rectangle((min(goal_line, inner_x), -width / 2), depth, width, **MARKING_STYLE)
        )
    goal_back_x = goal_line + side * GOAL_DEPTH
    ax.add_patch(
        Rectangle(
            (min(goal_line, goal_back_x), -GOAL_WIDTH_M / 2),
            GOAL_DEPTH,
            GOAL_WIDTH_M,
            **MARKING_STYLE,
        )
    )
    spot_x = goal_line - side * PENALTY_SPOT_DISTANCE
    ax.plot(spot_x, 0, marker="o", markersize=1.5, color=LINE_COLOUR, zorder=1)
    facing_centre = 0 if side < 0 else 180
    ax.add_patch(
        Arc(
            (spot_x, 0),
            2 * PENALTY_ARC_RADIUS,
            2 * PENALTY_ARC_RADIUS,
            theta1=facing_centre - PENALTY_ARC_HALF_ANGLE_DEGREES,
            theta2=facing_centre + PENALTY_ARC_HALF_ANGLE_DEGREES,
            **MARKING_STYLE,
        )
    )


def _fit_axes_to_pitch(ax: Axes) -> None:
    """The same limits and aspect on every panel, without ticks or a frame."""

    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_window(ax: Axes, window: SituationWindow) -> None:
    """Observed prefix as a solid line, continuation dashed; players at the prefix end."""

    observed = window.situation.tracking.ball[:, :2]
    _plot_players(ax, window.situation.tracking)
    _plot_ball_path(ax, observed, window.continuation.ball[:, :2])
    _mark_start_and_end(ax, observed)


def _plot_players(ax: Axes, tracking: TrackingSequence) -> None:
    """Each team's players on the pitch at the last frame of ``tracking``."""

    for players, colour in (
        (tracking.home_players[-1], HOME_COLOUR),
        (tracking.away_players[-1], AWAY_COLOUR),
    ):
        on_pitch = players[~np.isnan(players).any(axis=1)]
        ax.scatter(
            on_pitch[:, 0],
            on_pitch[:, 1],
            s=14,
            color=colour,
            alpha=PLAYER_ALPHA,
            zorder=2,
            linewidths=0,
        )


def _plot_ball_path(ax: Axes, observed: NDArray[np.float64], future: NDArray[np.float64]) -> None:
    """The observed ball path as a solid line, then the continuation dashed, if there is one."""

    ax.plot(
        observed[:, 0],
        observed[:, 1],
        color=OBSERVED_COLOUR,
        linewidth=OBSERVED_LINE_WIDTH,
        zorder=4,
    )
    if len(future):
        joined = np.vstack([observed[-1:], future])  # continue from where the prefix ends
        ax.plot(
            joined[:, 0],
            joined[:, 1],
            color=FUTURE_COLOUR,
            linewidth=FUTURE_LINE_WIDTH,
            linestyle="--",
            zorder=3,
        )


def _mark_start_and_end(ax: Axes, observed: NDArray[np.float64]) -> None:
    """A dot where the observed ball path starts and a ring where it ends."""

    ax.plot(*observed[0], marker="o", markersize=5, color=OBSERVED_COLOUR, zorder=5)
    ax.plot(
        *observed[-1],
        marker="o",
        markersize=6,
        markerfacecolor="white",
        markeredgecolor=OBSERVED_COLOUR,
        markeredgewidth=1.8,
        zorder=5,
    )


def panel_title(spec: PanelSpec) -> str:
    situation = spec.window.situation
    team = spec.window.segment.possession.team_id
    future_s = len(spec.window.continuation.timestamps) * _frame_seconds(spec.window)
    head = (
        spec.label
        if spec.distance is None
        else f"{spec.label}  ·  {spec.score_format.format(spec.distance)}"
    )
    return (
        f"{head}\n{situation.id}\n"
        f"{situation.match_id}  ·  period {situation.period}  ·  {team} in possession"
        f"  ·  +{future_s:.1f} s after"
    )


def _frame_seconds(window: SituationWindow) -> float:
    timestamps = window.situation.tracking.timestamps
    return float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 0.0


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            color=OBSERVED_COLOUR,
            linewidth=OBSERVED_LINE_WIDTH,
            label=f"Observed ball, first {PREFIX_SECONDS:g} s (used for DTW)",
        ),
        Line2D(
            [],
            [],
            color=FUTURE_COLOUR,
            linewidth=FUTURE_LINE_WIDTH,
            linestyle="--",
            label="What happened next (not used)",
        ),
        Line2D([], [], marker="o", linestyle="", color=OBSERVED_COLOUR, label="Start"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=OBSERVED_COLOUR,
            label=f"End of {PREFIX_SECONDS:g} s",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=HOME_COLOUR,
            alpha=PLAYER_ALPHA,
            label=f"Home players at {PREFIX_SECONDS:g} s",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=AWAY_COLOUR,
            alpha=PLAYER_ALPHA,
            label=f"Away players at {PREFIX_SECONDS:g} s",
        ),
    ]


def _draw_panel(ax: Axes, spec: PanelSpec, title_font_size: float) -> None:
    """One situation on its own pitch, titled with what it is."""

    draw_pitch(ax)
    plot_window(ax, spec.window)
    ax.set_title(panel_title(spec), fontsize=title_font_size, loc="left")


def _add_legend_and_title(fig: Figure, legend_columns: int, title: str) -> None:
    """The legend under the panels, and ``title`` above them unless it is empty."""

    fig.legend(
        handles=_legend_handles(),
        loc="outside lower center",
        ncols=legend_columns,
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
    )
    if title:
        fig.suptitle(title, fontsize=FIGURE_TITLE_FONT_SIZE)


def retrieval_figure(query: PanelSpec, neighbours: Sequence[PanelSpec], title: str = "") -> Figure:
    """2x2 figure: the query (top-left) and up to three neighbours, identical axes."""

    if len(neighbours) > MAX_RETRIEVAL_NEIGHBOURS:
        raise ValueError(
            f"at most {MAX_RETRIEVAL_NEIGHBOURS} neighbours fit the 2x2 layout, got {len(neighbours)}"
        )
    fig = Figure(figsize=(15, 10.5), layout="constrained")
    axes = fig.subplots(*RETRIEVAL_GRID, sharex=True, sharey=True).ravel()
    for ax, spec in zip(axes, [query, *neighbours], strict=False):
        _draw_panel(ax, spec, PANEL_TITLE_FONT_SIZE)
    for ax in axes[1 + len(neighbours) :]:
        ax.set_visible(False)
    _add_legend_and_title(fig, legend_columns=3, title=title)
    return fig


def comparison_figure(
    query: PanelSpec, rows: Sequence[tuple[str, Sequence[PanelSpec]]], title: str = ""
) -> Figure:
    """The query once (left column) and one row of up to three neighbours per method.

    ``rows`` is ``[(method_name, neighbours), ...]``; every panel shares the same axes.
    """

    if not rows:
        raise ValueError("need at least one method row")
    if any(len(neighbours) > MAX_NEIGHBOURS_PER_ROW for _, neighbours in rows):
        raise ValueError(f"at most {MAX_NEIGHBOURS_PER_ROW} neighbours per method row")
    n_rows = len(rows)
    fig = Figure(figsize=(21, 4.6 * n_rows + 1.2), layout="constrained")
    grid = fig.add_gridspec(n_rows, 1 + MAX_NEIGHBOURS_PER_ROW)
    _draw_panel(fig.add_subplot(grid[:, 0]), query, PANEL_TITLE_FONT_SIZE)
    for row, (method, neighbours) in enumerate(rows):
        _draw_method_row(fig, grid, row, method, neighbours)
    _add_legend_and_title(fig, legend_columns=6, title=title)
    return fig


def _draw_method_row(
    fig: Figure, grid: GridSpec, row: int, method: str, neighbours: Sequence[PanelSpec]
) -> None:
    """Row ``row`` of the grid, right of the query: ``method``'s neighbours, the method named
    on the left, and the cells it has no neighbour for hidden."""

    for col in range(MAX_NEIGHBOURS_PER_ROW):
        ax = fig.add_subplot(grid[row, col + 1])
        if col >= len(neighbours):
            ax.set_visible(False)
            continue
        _draw_panel(ax, neighbours[col], NEIGHBOUR_TITLE_FONT_SIZE)
        if col == 0:
            ax.set_ylabel(method, fontsize=12, fontweight="bold")
