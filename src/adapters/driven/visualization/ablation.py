"""E4's figures (``experiments/e4/e4-no-a-correction/PROTOCOL.md``): category contribution bars,
feature group contribution heatmaps and forward selection curves, drawn from E4's result
files, for E4's three temporal configurations or for those of its correction of A
(``experiments/e4/e4-a-correction/PROTOCOL.md``)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

from evaluation import CATEGORIES, TEMPORAL_CONFIGURATIONS
from situation_corpus import TARGET_NAMES

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e2dc", "#fcfcfb"
UNSUPPORTED_FILL, INELIGIBLE_FILL = "#bdbcb6", "#f0efec"
UNSUPPORTED_MARK, INELIGIBLE_MARK, NOT_RUN_MARK = "n/a", "—", "·"
# The validated categorical slots 1-3, one per temporal configuration, in a fixed order; the
# corrected A takes A's, since a figure shows one or the other.
CONFIGURATION_COLOURS = {
    "current_state": "#2a78d6",
    "instantaneous_state": "#2a78d6",
    "history_state": "#eb6834",
    "trajectory": "#1baf7a",
}
CONFIGURATION_LABELS = {
    "current_state": "A: current state",
    "instantaneous_state": "A: instantaneous state (corrected)",
    "history_state": "B: history-augmented state",
    "trajectory": "C: full trajectory",
}
E4_CONFIGURATIONS = tuple(TEMPORAL_CONFIGURATIONS)
TARGET_LABELS = {
    "next_action": "Next action",
    "possession_end": "Possession end",
    "final_third": "Final-third entry",
}
METRICS = ("brier", "log_loss")
METRIC_LABELS = {"brier": "Brier", "log_loss": "log-loss"}
MODE_LABELS = {
    "standalone": "standalone gain over the base rate",
    "additive": "additive contribution: gain(ball + X) − gain(ball)",
    "removal": "removal contribution: gain(full) − gain(full − X)",
}
STATUS_MARKS = {
    "unsupported": UNSUPPORTED_MARK,
    "ineligible": INELIGIBLE_MARK,
    "not run": NOT_RUN_MARK,
}
# B is dashed so that it stays visible where it follows A exactly.
CONFIGURATION_LINES = {
    "current_state": "-",
    "instantaneous_state": "-",
    "history_state": "--",
    "trajectory": "-",
}
# Diverging: red where a group hurts, blue where it helps, a gray midpoint at zero.
DIVERGING = LinearSegmentedColormap.from_list("e4", ["#d03b3b", "#f0efec", "#2a78d6"])
THOUSANDTHS = 1000  # heatmap cells are shown in thousandths
DARK_CELL_SHARE = 0.6  # beyond this share of the colour limit, a cell's text turns light

Row = Mapping[str, str]


def number(text: str | None) -> float:
    return float(text) if text not in (None, "") else math.nan


def label(name: str) -> str:
    return name.replace("_", " ")


def find(rows: Sequence[Row], **wanted: str) -> Row | None:
    """The first row with every ``wanted`` value, or None."""

    for row in rows:
        if all(row.get(key) == value for key, value in wanted.items()):
            return row
    return None


def value_column(mode: str, metric: str) -> str:
    return f"{metric}_gain" if mode == "standalone" else f"contribution_{metric}"


def style(axes: Axes) -> None:
    axes.set_facecolor(SURFACE)
    axes.tick_params(colors=MUTED, labelsize=8)

    for side in ("top", "right"):
        axes.spines[side].set_visible(False)

    for side in ("left", "bottom"):
        axes.spines[side].set_color(MUTED)


def configuration_legend(figure: Figure, configurations: Sequence[str]) -> None:
    figure.legend(
        handles=[
            Patch(color=CONFIGURATION_COLOURS[name], label=CONFIGURATION_LABELS[name])
            for name in configurations
        ],
        loc="outside lower center",
        ncols=len(configurations),
        frameon=False,
        fontsize=8,
    )


def category_bars(
    rows: Sequence[Row], mode: str, metric: str, configurations: Sequence[str] = E4_CONFIGURATIONS
) -> Figure:
    """E4a: one panel per target, the categories down the side and a bar per temporal
    configuration, with ``n/a`` or ``ineligible`` written where there is no bar."""

    chosen = [row for row in rows if row["stage"] == "E4a" and row["mode"] == mode]
    figure = Figure(figsize=(12, 5.2), layout="constrained", facecolor=SURFACE)
    panels = figure.subplots(1, len(TARGET_NAMES), sharey=True)

    for axes, target in zip(panels, TARGET_NAMES, strict=True):
        category_panel(axes, chosen, target, mode, metric, configurations)

    panels[0].set_yticks(range(len(CATEGORIES)), [label(name) for name in CATEGORIES])
    panels[0].invert_yaxis()
    configuration_legend(figure, configurations)
    figure.suptitle(f"E4a: {MODE_LABELS[mode]} ({METRIC_LABELS[metric]})", fontsize=11, color=INK)
    return figure


def category_panel(
    axes: Axes,
    rows: Sequence[Row],
    target: str,
    mode: str,
    metric: str,
    configurations: Sequence[str],
) -> None:
    style(axes)
    axes.axvline(0, color=INK, linewidth=0.8)
    height = 0.8 / len(configurations)
    middle = (len(configurations) - 1) / 2

    for offset, configuration in enumerate(configurations):
        for index, category in enumerate(CATEGORIES):
            row = find(rows, configuration=configuration, subject=category, target=target)
            y = index + (offset - middle) * height
            draw_bar(axes, row, y, height, mode, metric, configuration)

    axes.set_title(TARGET_LABELS[target], fontsize=10, color=INK)
    axes.set_xlabel(f"{METRIC_LABELS[metric]} gain", fontsize=8, color=MUTED)
    axes.grid(axis="x", color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    centre_on_zero(axes)


def draw_bar(
    axes: Axes,
    row: Row | None,
    y: float,
    height: float,
    mode: str,
    metric: str,
    configuration: str,
) -> None:
    """One configuration's bar, with its match-level interval for a contribution."""

    status = row["status"] if row is not None else "not run"
    if row is None or status != "evaluated":
        text = UNSUPPORTED_MARK if status == "unsupported" else status
        axes.text(0, y, f" {text}", va="center", fontsize=6.5, color=MUTED, style="italic")
        return

    value = number(row[value_column(mode, metric)])
    axes.barh(y, value, height=height * 0.9, color=CONFIGURATION_COLOURS[configuration])
    if mode == "standalone":
        return

    low = number(row[f"contribution_{metric}_low"])
    high = number(row[f"contribution_{metric}_high"])
    errors = [[value - low], [high - value]]
    axes.errorbar(value, y, xerr=errors, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)


def centre_on_zero(axes: Axes) -> None:
    """Make the x axis symmetric about zero, so that gains and losses read alike."""

    low, high = axes.get_xlim()
    extent = max(abs(low), abs(high))
    axes.set_xlim(-extent, extent)


def heatmap_cells(
    rows: Sequence[Row],
    mode: str,
    metric: str,
    configurations: Sequence[str] = E4_CONFIGURATIONS,
) -> tuple[NDArray[np.float64], dict[tuple[int, int], str]]:
    """Every group's value (in thousandths) by temporal configuration and target, and the
    cells that have none, marked ``n/a`` (unsupported) or ``—`` (ineligible)."""

    chosen = [row for row in rows if row["stage"] == "E4b" and row["mode"] == mode]
    cells = columns(configurations)
    values = np.full((len(GROUPS), len(cells)), np.nan)
    marks: dict[tuple[int, int], str] = {}

    for row_index, group in enumerate(GROUPS):
        for column_index, (configuration, target) in enumerate(cells):
            row = find(chosen, configuration=configuration, subject=group, target=target)
            status = row["status"] if row is not None else "not run"
            if row is not None and status == "evaluated":
                values[row_index, column_index] = (
                    number(row[value_column(mode, metric)]) * THOUSANDTHS
                )
            else:
                marks[(row_index, column_index)] = STATUS_MARKS[status]

    return values, marks


GROUPS = [group for groups in CATEGORIES.values() for group in groups]


def columns(configurations: Sequence[str]) -> list[tuple[str, str]]:
    """The heatmap's columns: every target of each configuration in turn."""

    return [(name, target) for name in configurations for target in TARGET_NAMES]


def group_heatmap(
    rows: Sequence[Row],
    mode: str,
    metric: str,
    limit: float,
    configurations: Sequence[str] = E4_CONFIGURATIONS,
) -> Figure:
    """E4b: every group, by category, against every temporal configuration and target,
    coloured by its contribution on a scale symmetric about zero."""

    values, marks = heatmap_cells(rows, mode, metric, configurations)
    figure = Figure(figsize=(9.5, 11), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()

    norm = TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)
    image = axes.imshow(np.ma.masked_invalid(values), cmap=DIVERGING, norm=norm, aspect="auto")
    write_cells(axes, values, marks, limit)
    label_heatmap(axes, configurations)

    heatmap_colourbar(figure, axes, image, mode, metric)
    figure.suptitle(f"E4b: {MODE_LABELS[mode]} ({METRIC_LABELS[metric]})", fontsize=11, color=INK)
    return figure


def write_cells(
    axes: Axes, values: NDArray[np.float64], marks: Mapping[tuple[int, int], str], limit: float
) -> None:
    """Each cell's value, and a grey (hatched if unsupported) cell where there is none."""

    for (row_index, column_index), text in marks.items():
        unsupported = text == UNSUPPORTED_MARK
        fill = UNSUPPORTED_FILL if unsupported else INELIGIBLE_FILL
        corner = (column_index - 0.5, row_index - 0.5)
        axes.add_patch(Rectangle(corner, 1, 1, color=fill, hatch="///" if unsupported else None))
        axes.text(column_index, row_index, text, ha="center", va="center", fontsize=7, color=MUTED)

    for (row_index, column_index), value in np.ndenumerate(values):
        if math.isnan(value):
            continue
        colour = SURFACE if abs(value) > DARK_CELL_SHARE * limit else INK
        position = (column_index, row_index)
        axes.text(*position, f"{value:+.1f}", ha="center", va="center", fontsize=6.5, color=colour)


def label_heatmap(axes: Axes, configurations: Sequence[str]) -> None:
    """Targets below, temporal configurations above, groups on the left and categories on
    the right, with lines between categories and between configurations."""

    cells = columns(configurations)
    target_names = [TARGET_LABELS[target] for _, target in cells]
    axes.set_xticks(range(len(cells)), target_names, rotation=45, ha="right", fontsize=8)
    axes.set_yticks(range(len(GROUPS)), [label(group) for group in GROUPS], fontsize=8)

    sizes = [len(groups) for groups in CATEGORIES.values()]
    boundaries = np.cumsum(sizes)[:-1]
    for boundary in boundaries:
        axes.axhline(boundary - 0.5, color=INK, linewidth=0.8)

    for boundary in range(len(TARGET_NAMES), len(cells), len(TARGET_NAMES)):
        axes.axvline(boundary - 0.5, color=INK, linewidth=1.2)

    middles = [index * len(TARGET_NAMES) + 1 for index in range(len(configurations))]
    names = [CONFIGURATION_LABELS[name] for name in configurations]
    axes.secondary_xaxis("top").set_xticks(middles, names, fontsize=9)

    starts = np.concatenate([[0], boundaries])
    centres = [start + (size - 1) / 2 for start, size in zip(starts, sizes, strict=True)]
    axes.secondary_yaxis("right").set_yticks(
        centres, [label(name) for name in CATEGORIES], fontsize=8
    )


def heatmap_colourbar(figure: Figure, axes: Axes, image: AxesImage, mode: str, metric: str) -> None:
    quantity = "gain" if mode == "standalone" else "contribution"
    meaning = "beats the base rate" if mode == "standalone" else "helps"

    bar = figure.colorbar(image, ax=axes, shrink=0.5, location="bottom")
    bar.set_label(
        f"{METRIC_LABELS[metric]} {quantity} (×10⁻³). Blue: the group {meaning}; red: it "
        f"hurts. {UNSUPPORTED_MARK}: unsupported, {INELIGIBLE_MARK}: ineligible, "
        f"{NOT_RUN_MARK}: not run",
        fontsize=8,
    )


def colour_limit(rows: Sequence[Row], modes: Sequence[str], metric: str) -> float:
    """The largest absolute value (in thousandths) among the E4b rows of ``modes``: one
    symmetric limit, so that heatmaps drawn with it read on the same scale."""

    values = [
        abs(number(row[value_column(row["mode"], metric)])) * THOUSANDTHS
        for row in rows
        if row["stage"] == "E4b" and row["mode"] in modes and row["status"] == "evaluated"
    ]
    finite = [value for value in values if not math.isnan(value)]
    return max(finite, default=1.0)


def selection_steps(selection: Mapping[str, Any]) -> list[tuple[list[str], float]]:
    """The selection after each accepted iteration, with its score, from ball-only on."""

    iterations = selection["iterations"]
    steps = [(list(iterations[0]["selected_before"]), float(iterations[0]["score_before"]))]

    for iteration in iterations:
        if not iteration["accepted"]:
            continue
        scores = {candidate["group"]: candidate["score"] for candidate in iteration["candidates"]}
        steps.append((list(iteration["selected_after"]), float(scores[iteration["winner"]])))

    return steps


def selection_curve(selections: Mapping[str, Any]) -> Figure:
    """E4c: each branch's macro Brier skill as it adds groups, each step labelled with the
    group it added."""

    figure = Figure(figsize=(9, 5.5), layout="constrained", facecolor=SURFACE)
    axes = figure.subplots()
    style(axes)

    for name, selection in selections.items():
        steps = selection_steps(selection)
        sizes, scores = [len(groups) for groups, _ in steps], [score for _, score in steps]
        plot_branch(axes, name, sizes, scores, marker_size=5)
        annotate_steps(axes, steps)

    axes.set_xlabel("feature groups selected", fontsize=9, color=MUTED)
    axes.set_ylabel("macro Brier skill score", fontsize=9, color=MUTED)
    axes.grid(color=GRID, linewidth=0.6)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.legend(frameon=False, fontsize=8)
    figure.suptitle("E4c: forward selection from ball position alone", fontsize=11, color=INK)
    return figure


def plot_branch(
    axes: Axes, name: str, x: Sequence[int], y: Sequence[float], marker_size: int
) -> None:
    """One temporal configuration's line, in its colour and line style."""

    axes.plot(
        x,
        y,
        CONFIGURATION_LINES[name],
        color=CONFIGURATION_COLOURS[name],
        linewidth=2,
        marker="o",
        markersize=marker_size,
        label=CONFIGURATION_LABELS[name],
    )


def annotate_steps(axes: Axes, steps: Sequence[tuple[list[str], float]]) -> None:
    for (groups, score), (previous, _) in zip(steps[1:], steps, strict=False):
        added = next(group for group in groups if group not in previous)
        axes.annotate(
            label(added),
            (len(groups), score),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7,
            color=MUTED,
        )


def branch_gains(
    name: str,
    selection: Mapping[str, Any],
    references: Sequence[Row],
    candidates: Sequence[Row],
    target: str,
    metric: str,
) -> list[float]:
    """The gain on one target at each step of a selection: ball-only, then each accepted
    winner."""

    ball = find(references, configuration=name, reference="ball_only", target=target)
    gains = [number(ball[f"{metric}_gain"])] if ball is not None else []
    rows = [row for row in candidates if row["configuration"] == name and row["target"] == target]

    for iteration in selection["iterations"]:
        if not iteration["accepted"]:
            continue
        row = find(rows, iteration=str(iteration["iteration"]), candidate=iteration["winner"])
        if row is not None:
            gains.append(number(row[f"{metric}_gain"]))

    return gains


def target_curves(
    selections: Mapping[str, Any], references: Sequence[Row], candidates: Sequence[Row]
) -> Figure:
    """E4c by target: each branch's Brier and log-loss gain as it adds groups."""

    figure = Figure(figsize=(12, 6.5), layout="constrained", facecolor=SURFACE)
    panels = figure.subplots(len(METRICS), len(TARGET_NAMES))

    for (metric_index, metric), (target_index, target) in (
        (metric_item, target_item)
        for metric_item in enumerate(METRICS)
        for target_item in enumerate(TARGET_NAMES)
    ):
        axes = panels[metric_index, target_index]
        for name, selection in selections.items():
            gains = branch_gains(name, selection, references, candidates, target, metric)
            plot_branch(axes, name, range(1, len(gains) + 1), gains, marker_size=4)

        gain_panel(axes, target, metric)

    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    figure.suptitle("E4c: gain over the base rate along each selection", fontsize=11, color=INK)
    return figure


def gain_panel(axes: Axes, target: str, metric: str) -> None:
    style(axes)
    axes.axhline(0, color=INK, linewidth=0.6)
    axes.grid(color=GRID, linewidth=0.6)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_title(f"{TARGET_LABELS[target]}: {METRIC_LABELS[metric]} gain", fontsize=9, color=INK)
    axes.set_xlabel("feature groups selected", fontsize=8, color=MUTED)


def ablation_figures(
    trials: Sequence[Row],
    references: Sequence[Row],
    selections: Mapping[str, Any],
    candidates: Sequence[Row],
    configurations: Sequence[str] = E4_CONFIGURATIONS,
) -> dict[str, Figure]:
    """Every E4 development figure for ``configurations`` (E4's three by default), by file
    name without its extension."""

    figures: dict[str, Figure] = {}
    for metric in METRICS if trials else ():
        for mode in ("standalone", "additive", "removal"):
            figures[f"e4a_{mode}_{metric}"] = category_bars(trials, mode, metric, configurations)

        shared = colour_limit(trials, ("additive", "removal"), metric)
        for mode in ("additive", "removal"):
            figures[f"e4b_{mode}_{metric}"] = group_heatmap(
                trials, mode, metric, shared, configurations
            )

        standalone = colour_limit(trials, ("standalone",), metric)
        figures[f"e4b_standalone_{metric}"] = group_heatmap(
            trials, "standalone", metric, standalone, configurations
        )

    if selections:
        figures["e4c_selection"] = selection_curve(selections)
        figures["e4c_targets"] = target_curves(selections, references, candidates)

    return figures
