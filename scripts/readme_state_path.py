"""Draw the README's state-versus-path chart, and print its table.

    uv run python scripts/readme_state_path.py    # assets/state-path-light.svg and -dark.svg

Reads the four recorded evaluations of the state-versus-path grid (D47, D48) on the 42
development matches (D39). Each line is one similarity measure, and each point is its Brier
score gained over the base rate, averaged over the three outcomes, when it compares more or less
of the situation's past. ``end_state`` is drawn as a reference line.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

RECORDS = Path("outputs/evaluations")
# setting -> (its record, its name on the axis, under the name), from the most path to the most state
SETTINGS = {
    "full_dtw": ("2026-12-13_22-52-10_grid-full-dtw", "Whole 5 s", "time-warped"),
    "full_aligned": ("2026-12-13_22-56-40_grid-full-aligned", "Whole 5 s", "frame by frame"),
    "last_second": ("2026-12-13_23-00-31_grid-last-1s", "Last 1 s", "frame by frame"),
    "last_frame": ("2026-12-13_23-02-39_grid-last-frame", "Last frame", "now"),
}
PRIMARY_K = "20"
TARGETS = ("next_action", "possession_end", "final_third")
MEASURES = {
    "ball": "Ball",
    "multi_agent": "Ball + team shape",
    "interaction": "Ball + shape + interactions",
}
REFERENCE = "end_state"
REFERENCE_SETTING = "full_dtw"  # the run that also scored end_state, which has no setting

WIDTH, HEIGHT = 880, 400
LEFT, RIGHT, TOP, BOTTOM = 70, 250, 30, 70
LOWEST, HIGHEST = 0.045, 0.073  # the range of the axis, in Brier score gained
TICKS = (0.05, 0.06, 0.07)
LABEL_SPACING = 18


@dataclass(frozen=True)
class Theme:
    """Colours that read on one of GitHub's page backgrounds."""

    page: str
    ink: str
    muted: str
    grid: str
    highlight: str
    lines: dict[str, str]


THEMES = {
    "light": Theme(
        "#ffffff",
        "#1f2328",
        "#59636e",
        "#d8dee4",
        "#1a7f45",
        {"ball": "#7d8590", "multi_agent": "#0969da", "interaction": "#bc4c00"},
    ),
    "dark": Theme(
        "#0d1117",
        "#f0f6fc",
        "#9198a1",
        "#30363d",
        "#3fb872",
        {"ball": "#8b949e", "multi_agent": "#4493f8", "interaction": "#f0883e"},
    ),
}


def read_mean_gains(record: Path) -> dict[str, float]:
    """Every method's Brier score gained over the base rate at the primary k, averaged over the
    three outcomes."""

    with (record / "scores.csv").open(encoding="utf-8") as file:
        scores = {
            (row["method"], row["target"]): float(row["brier"])
            for row in csv.DictReader(file)
            if row["k"] in (PRIMARY_K, "")  # the base rate has no k
        }

    methods = {method for method, _ in scores} - {"base_rate"}
    return {
        method: fmean(scores["base_rate", target] - scores[method, target] for target in TARGETS)
        for method in methods
    }


def read_grid(records: Path) -> dict[str, dict[str, float]]:
    """The mean gain by setting and method."""

    return {
        setting: read_mean_gains(records / record) for setting, (record, _, _) in SETTINGS.items()
    }


def x_of(index: int) -> float:
    return LEFT + index * (WIDTH - LEFT - RIGHT) / (len(SETTINGS) - 1)


def y_of(gain: float) -> float:
    return TOP + (HEIGHT - TOP - BOTTOM) * (HIGHEST - gain) / (HIGHEST - LOWEST)


def text(x: float, y: float, words: str, classes: str = "", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{classes}" text-anchor="{anchor}">{words}</text>'


def spread(wanted: dict[str, float]) -> dict[str, float]:
    """Label heights as close to the wanted ones as possible, at least ``LABEL_SPACING`` apart."""

    placed: dict[str, float] = {}
    previous = float("-inf")
    for method, y in sorted(wanted.items(), key=lambda item: item[1]):
        placed[method] = max(y, previous + LABEL_SPACING)
        previous = placed[method]

    return placed


def axes() -> str:
    """The gridlines, the gain axis and the settings along the bottom."""

    drawn = []
    for tick in TICKS:
        y = y_of(tick)
        drawn.append(f'<path class="grid" d="M{LEFT - 20} {y:.1f}H{WIDTH - RIGHT + 20}"/>')
        drawn.append(text(LEFT - 28, y + 5, f"+{tick:.2f}", "small", "end"))

    bottom = HEIGHT - BOTTOM
    for index, (_, name, detail) in enumerate(SETTINGS.values()):
        drawn.append(text(x_of(index), bottom + 24, name, "", "middle"))
        drawn.append(text(x_of(index), bottom + 42, detail, "small", "middle"))

    drawn.append(text(x_of(0), bottom + 64, "← more of the path", "small", "middle"))
    drawn.append(text(x_of(len(SETTINGS) - 1), bottom + 64, "only the state →", "small", "middle"))
    drawn.append(text(LEFT - 28, TOP - 12, "Brier score gained over the base rate", "small"))
    return "".join(drawn)


def lines(grid: dict[str, dict[str, float]], theme: Theme) -> str:
    """One line per similarity measure, labelled at its right end, and the reference line."""

    drawn = []
    reference = grid[REFERENCE_SETTING][REFERENCE]
    y = y_of(reference)
    drawn.append(f'<path class="reference" d="M{LEFT - 20} {y:.1f}H{WIDTH - RIGHT + 20}"/>')

    last = list(SETTINGS)[-1]
    label_heights = spread({method: y_of(grid[last][method]) for method in MEASURES})
    label_heights[REFERENCE] = y
    for method, name in MEASURES.items():
        colour = theme.lines[method]
        points = [
            (x_of(index), y_of(grid[setting][method])) for index, setting in enumerate(SETTINGS)
        ]
        path = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        drawn.append(f'<path d="M{path}" style="stroke:{colour};stroke-width:2.5"/>')
        drawn += [
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" style="fill:{colour}"/>' for x, y in points
        ]

        label_x, label_y = WIDTH - RIGHT + 30, label_heights[method] + 5
        drawn.append(
            f'<text x="{label_x}" y="{label_y:.1f}" style="fill:{colour}" class="strong">{name}</text>'
        )

    drawn.append(text(WIDTH - RIGHT + 30, y - 4, "End state", "strong highlight"))
    drawn.append(
        text(WIDTH - RIGHT + 30, y + 13, f"37 features, last 0.2 s: +{reference:.3f}", "small")
    )
    return "".join(drawn)


def style(theme: Theme) -> str:
    """The chart's stylesheet, in the colours of one theme."""

    return f"""
text{{font:14.5px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:{theme.ink}}}
.strong{{font-weight:600}}
.small{{font-size:12.5px;fill:{theme.muted}}}
.highlight{{fill:{theme.highlight}}}
path{{fill:none;stroke-linecap:round;stroke-linejoin:round}}
.grid{{stroke:{theme.grid}}}
.reference{{stroke:{theme.highlight};stroke-width:2.5;stroke-dasharray:7 6}}
"""


def chart(theme: Theme, grid: dict[str, dict[str, float]]) -> str:
    """The whole chart: the settings along the bottom, one line per similarity measure."""

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">
<title>Brier score gained over the base rate, by how much of the past each measure compares</title>
<style>{style(theme)}</style>
{axes()}
{lines(grid, theme)}
</svg>
"""


def grid_table(grid: dict[str, dict[str, float]]) -> str:
    """The table in the README: the mean gain of every cell, the best in bold."""

    best = max(grid[setting][method] for setting in SETTINGS for method in MEASURES)
    header = ["", *(f"{name}, {detail}" for _, name, detail in SETTINGS.values())]
    table = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    for method, name in MEASURES.items():
        gains = [grid[setting][method] for setting in SETTINGS]
        cells = [f"**{gain:+.4f}**" if gain == best else f"{gain:+.4f}" for gain in gains]
        table.append(f"| {name} (`{method}`) | {' | '.join(cells)} |")

    return "\n".join(table) + f"\n\n`end_state`: {grid[REFERENCE_SETTING][REFERENCE]:+.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the README's state-versus-path chart.")
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    grid = read_grid(args.records)
    for name, theme in THEMES.items():
        drawn = chart(theme, grid)
        (args.out_dir / f"state-path-{name}.svg").write_text(drawn, encoding="utf-8")

    print(grid_table(grid))


if __name__ == "__main__":
    main()
