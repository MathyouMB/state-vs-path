"""Matplotlib pitch plots for situations and their retrieved precedents.

Coordinates are centre-origin metres on a 105 x 68 m pitch, y pointing up
(the convention used by dataset_loaders). Uses matplotlib.figure.Figure
directly, so no GUI backend is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle

from segmentation.possessions import SituationWindow

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
MARGIN = 4.0
X_LIMITS = (-PITCH_LENGTH / 2 - MARGIN, PITCH_LENGTH / 2 + MARGIN)
Y_LIMITS = (-PITCH_WIDTH / 2 - MARGIN, PITCH_WIDTH / 2 + MARGIN)

PITCH_COLOUR = "#f4f7f2"
LINE_COLOUR = "#9aa59a"
OBSERVED_COLOUR = "#1f5fbf"  # observed 5 s prefix (used for similarity)
FUTURE_COLOUR = "#e0761b"  # continuation (never used for similarity)
HOME_COLOUR = "#d43d51"
AWAY_COLOUR = "#3a3a3a"


@dataclass(frozen=True)
class PanelSpec:
    window: SituationWindow
    label: str  # e.g. "Query" or "#1"
    distance: float | None = None
    score_format: str = "DTW {:.2f} m/frame"  # how `distance` is shown in the title


def draw_pitch(ax: Axes) -> None:
    """Draw pitch markings and fix limits/aspect so every panel is identical."""

    half_l, half_w = PITCH_LENGTH / 2, PITCH_WIDTH / 2
    style: dict[str, Any] = {"color": LINE_COLOUR, "linewidth": 1.0, "fill": False, "zorder": 1}
    ax.set_facecolor(PITCH_COLOUR)
    ax.add_patch(Rectangle((-half_l, -half_w), PITCH_LENGTH, PITCH_WIDTH, **style))
    ax.plot([0, 0], [-half_w, half_w], color=LINE_COLOUR, linewidth=1.0, zorder=1)
    ax.add_patch(Circle((0, 0), 9.15, **style))
    for side in (-1, 1):
        goal_line = side * half_l
        box_x = goal_line - side * 16.5
        six_x = goal_line - side * 5.5
        ax.add_patch(Rectangle((min(goal_line, box_x), -20.16), 16.5, 40.32, **style))
        ax.add_patch(Rectangle((min(goal_line, six_x), -9.16), 5.5, 18.32, **style))
        ax.add_patch(Rectangle((min(goal_line, goal_line + side * 2), -3.66), 2, 7.32, **style))
        spot_x = goal_line - side * 11
        ax.plot(spot_x, 0, marker="o", markersize=1.5, color=LINE_COLOUR, zorder=1)
        theta = 0 if side < 0 else 180
        ax.add_patch(Arc((spot_x, 0), 18.3, 18.3, theta1=theta - 53, theta2=theta + 53, **style))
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
    future = window.continuation.ball[:, :2]

    last = window.situation.tracking
    for players, colour in (
        (last.home_players[-1], HOME_COLOUR),
        (last.away_players[-1], AWAY_COLOUR),
    ):
        on_pitch = players[~np.isnan(players).any(axis=1)]
        ax.scatter(
            on_pitch[:, 0], on_pitch[:, 1], s=14, color=colour, alpha=0.45, zorder=2, linewidths=0
        )

    ax.plot(observed[:, 0], observed[:, 1], color=OBSERVED_COLOUR, linewidth=2.2, zorder=4)
    if len(future):
        joined = np.vstack([observed[-1:], future])  # continue from where the prefix ends
        ax.plot(
            joined[:, 0], joined[:, 1], color=FUTURE_COLOUR, linewidth=1.8, linestyle="--", zorder=3
        )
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
    t = window.situation.tracking.timestamps
    return float(np.median(np.diff(t))) if len(t) > 1 else 0.0


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            color=OBSERVED_COLOUR,
            linewidth=2.2,
            label="Observed ball, first 5 s (used for DTW)",
        ),
        Line2D(
            [],
            [],
            color=FUTURE_COLOUR,
            linewidth=1.8,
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
            label="End of 5 s",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=HOME_COLOUR,
            alpha=0.45,
            label="Home players at 5 s",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=AWAY_COLOUR,
            alpha=0.45,
            label="Away players at 5 s",
        ),
    ]


def retrieval_figure(query: PanelSpec, neighbours: Sequence[PanelSpec], title: str = "") -> Figure:
    """2x2 figure: the query (top-left) and up to three neighbours, identical axes."""

    if len(neighbours) > 3:
        raise ValueError(f"at most 3 neighbours fit the 2x2 layout, got {len(neighbours)}")
    fig = Figure(figsize=(15, 10.5), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True).ravel()
    for ax, spec in zip(axes, [query, *neighbours], strict=False):
        draw_pitch(ax)
        plot_window(ax, spec.window)
        ax.set_title(panel_title(spec), fontsize=9.5, loc="left")
    for ax in axes[1 + len(neighbours) :]:
        ax.set_visible(False)

    fig.legend(
        handles=_legend_handles(), loc="outside lower center", ncols=3, frameon=False, fontsize=9
    )
    if title:
        fig.suptitle(title, fontsize=13)
    return fig


def comparison_figure(
    query: PanelSpec, rows: Sequence[tuple[str, Sequence[PanelSpec]]], title: str = ""
) -> Figure:
    """The query once (left column) and one row of up to three neighbours per method.

    ``rows`` is ``[(method_name, neighbours), ...]``; every panel shares the same axes.
    """

    if not rows:
        raise ValueError("need at least one method row")
    if any(len(neighbours) > 3 for _, neighbours in rows):
        raise ValueError("at most 3 neighbours per method row")
    n_rows = len(rows)
    fig = Figure(figsize=(21, 4.6 * n_rows + 1.2), layout="constrained")
    grid = fig.add_gridspec(n_rows, 4)

    query_ax = fig.add_subplot(grid[:, 0])
    draw_pitch(query_ax)
    plot_window(query_ax, query.window)
    query_ax.set_title(panel_title(query), fontsize=9.5, loc="left")

    for row, (method, neighbours) in enumerate(rows):
        for col in range(3):
            ax = fig.add_subplot(grid[row, col + 1])
            if col >= len(neighbours):
                ax.set_visible(False)
                continue
            draw_pitch(ax)
            plot_window(ax, neighbours[col].window)
            ax.set_title(panel_title(neighbours[col]), fontsize=8.5, loc="left")
            if col == 0:
                ax.set_ylabel(method, fontsize=12, fontweight="bold")

    fig.legend(
        handles=_legend_handles(), loc="outside lower center", ncols=6, frameon=False, fontsize=9
    )
    if title:
        fig.suptitle(title, fontsize=13)
    return fig
