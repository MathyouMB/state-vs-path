"""Draw the README's results chart, and print its table of scores.

    uv run python scripts/readme_results.py    # assets/results-light.svg and results-dark.svg

Reads the two recorded evaluations (D16) that ``docs/methods/end_state.md`` reports, on all 83
matches and on ``end_state``'s 41 test matches (D39). Each mark of the chart is how much lower a
method's Brier score is than ball-only retrieval's on one outcome, over all 83, with its paired
bootstrap 95% interval.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

RECORDS = Path("outputs/evaluations")
ALL_MATCHES, TEST_MATCHES = "2026-12-01_14-50-59_corpus-83", "2026-12-01_16-59-47_end-state-test-41"
PRIMARY_K = "20"
BASELINE = "ball"
HIGHLIGHTED = "end_state"
NOT_RETRIEVAL = "gradient_boosting"

TARGETS = {
    "next_action": "The next action",
    "possession_end": "How the possession ends",
    "final_third": "Reaching the final third",
}
# method -> its name in the chart and what it compares. A group is a claim of its own.
GROUPS = (
    {
        "multi_agent": ("Ball + team shape", "over the whole 5 s"),
        "interaction": ("Ball + shape + interactions", "pressure, support, closing speed"),
        "play2vec": ("Learned embedding", "play2vec, over the whole 5 s"),
    },
    {"end_state": ("End state", "only the last 0.2 s")},
    {"gradient_boosting": ("Gradient boosting", "a classifier, no precedents")},
)
TABLE_ROWS = {
    "base_rate": "base rate",
    "play2vec": "`play2vec`",
    "interaction": "`interaction`",
    "multi_agent": "`multi_agent`",
    "ball": "`ball` (StratAlign 1.0)",
    "gradient_boosting": "`gradient_boosting` (no retrieval)",
    "end_state": "`end_state`",
}

WIDTH = 880
LABELS_WIDTH = 232
PANEL_WIDTH, PANEL_GAP = 196, 20
LOWEST, HIGHEST = -0.034, 0.034  # the range of every panel, in Brier score
TICKS = (-0.02, 0.0, 0.02)
TOP, ROW_HEIGHT, GROUP_GAP, AXIS_HEIGHT = 46, 42, 10, 52
ROWS = sum(len(group) for group in GROUPS)
ROWS_HEIGHT = ROWS * ROW_HEIGHT + (len(GROUPS) - 1) * GROUP_GAP
HEIGHT = TOP + ROWS_HEIGHT + AXIS_HEIGHT


@dataclass(frozen=True)
class Theme:
    """Colours that read on one of GitHub's page backgrounds."""

    page: str
    ink: str
    muted: str
    grid: str
    mark: str
    highlight: str


THEMES = {
    "light": Theme("#ffffff", "#1f2328", "#59636e", "#d8dee4", "#7d8590", "#1a7f45"),
    "dark": Theme("#0d1117", "#f0f6fc", "#9198a1", "#30363d", "#8b949e", "#3fb872"),
}


@dataclass(frozen=True)
class Improvement:
    """How much lower a Brier score is than the baseline's, with its 95% interval."""

    mean: float
    low: float
    high: float


def read_improvements(record: Path) -> dict[tuple[str, str], Improvement]:
    """Every method's improvement over ``BASELINE``, by method and target."""

    with (record / "comparisons.csv").open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["baseline"] == BASELINE]

    return {
        (row["method"], row["target"]): Improvement(
            mean=-float(row["mean_diff"]), low=-float(row["ci_high"]), high=-float(row["ci_low"])
        )
        for row in rows
        if row["metric"] == "brier"
    }


def text(x: float, y: float, words: str, classes: str = "", anchor: str = "start") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{classes}" text-anchor="{anchor}">{words}</text>'


def line(x1: float, y1: float, x2: float, y2: float, classes: str) -> str:
    return f'<path class="{classes}" d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}"/>'


def rows() -> list[tuple[str, str, str, float]]:
    """``(method, name, what it compares, y)`` for every row, with a gap between groups."""

    placed, y = [], TOP + ROW_HEIGHT / 2
    for group in GROUPS:
        for method, (name, compares) in group.items():
            placed.append((method, name, compares, y))
            y += ROW_HEIGHT

        y += GROUP_GAP

    return placed


def row_labels() -> str:
    """The methods' names, and under them what the axis measures."""

    labels = []
    for method, name, compares, y in rows():
        emphasis = "strong" if method == HIGHLIGHTED else ""
        labels += [text(0, y - 2, name, emphasis), text(0, y + 15, compares, "small")]

    bottom = TOP + ROWS_HEIGHT
    labels.append(text(0, bottom + 18, "Brier score gained over the", "small"))
    labels.append(text(0, bottom + 38, "ball alone, 95% intervals", "small"))
    return "".join(labels)


def panel(target: str, left: float, improvements: dict[tuple[str, str], Improvement]) -> str:
    """One outcome: every method's improvement over ball-only retrieval, which is the zero line."""

    def x(value: float) -> float:
        return left + PANEL_WIDTH * (value - LOWEST) / (HIGHEST - LOWEST)

    bottom = TOP + ROWS_HEIGHT
    drawn = [text(x(0), 16, TARGETS[target], "strong", "middle")]
    for tick in TICKS:
        label = f"{tick:+.2f}".replace("-", "−") if tick else "ball only"
        drawn.append(line(x(tick), TOP - 8, x(tick), bottom, "grid" if tick else "zero"))
        drawn.append(text(x(tick), bottom + 18, label, "small", "middle"))

    drawn.append(text(x(TICKS[0]), bottom + 38, "← worse", "small", "middle"))
    drawn.append(text(x(TICKS[-1]), bottom + 38, "better →", "small", "middle"))

    for method, _, _, y in rows():
        highlighted = method == HIGHLIGHTED
        mark, radius = ("highlight", 6.5) if highlighted else ("mark", 4.5)
        dot = "open" if method == NOT_RETRIEVAL else f"{mark}-dot"

        found = improvements[method, target]
        drawn.append(line(x(found.low), y, x(found.high), y, mark))
        drawn.append(f'<circle class="{dot}" cx="{x(found.mean):.1f}" cy="{y:.1f}" r="{radius}"/>')
        if highlighted:
            drawn.append(text(x(found.mean), y - 13, f"{found.mean:+.3f}", "strong", "middle"))

    return "".join(drawn)


def style(theme: Theme) -> str:
    """The chart's stylesheet, in the colours of one theme."""

    return f"""
text{{font:14.5px -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:{theme.ink}}}
.strong{{font-weight:600}}
.small{{font-size:12.5px;fill:{theme.muted}}}
path{{fill:none;stroke-linecap:round}}
.grid{{stroke:{theme.grid}}}
.zero{{stroke:{theme.muted};stroke-width:1.5}}
.mark{{stroke:{theme.mark};stroke-width:2}}
.highlight{{stroke:{theme.highlight};stroke-width:3.5}}
.mark-dot{{fill:{theme.mark}}}
.highlight-dot{{fill:{theme.highlight}}}
.open{{fill:{theme.page};stroke:{theme.mark};stroke-width:2}}
"""


def chart(theme: Theme, improvements: dict[tuple[str, str], Improvement]) -> str:
    """The whole chart: the methods down the side, one panel per outcome."""

    panels = [
        panel(target, LABELS_WIDTH + index * (PANEL_WIDTH + PANEL_GAP), improvements)
        for index, target in enumerate(TARGETS)
    ]

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">
<title>Brier score gained over ball-only retrieval, with 95% intervals</title>
<style>{style(theme)}</style>
{row_labels()}
{"\n".join(panels)}
</svg>
"""


def read_scores(record: Path) -> dict[tuple[str, str], float]:
    """Every method's Brier score at the primary k, by method and target."""

    with (record / "scores.csv").open(encoding="utf-8") as file:
        return {
            (row["method"], row["target"]): float(row["brier"])
            for row in csv.DictReader(file)
            if row["k"] in (PRIMARY_K, "")  # the base rate has no k
        }


def mean_gains(scores: dict[tuple[str, str], float]) -> dict[str, float]:
    """How much lower each method's score is than the base rate's, averaged over the outcomes."""

    return {
        method: fmean(scores["base_rate", target] - scores[method, target] for target in TARGETS)
        for method in TABLE_ROWS
        if method != "base_rate"
    }


def table_column(values: dict[str, float], best: float, number_format: str) -> dict[str, str]:
    """A column of the table by method, the best value in bold."""

    return {
        method: f"**{value:{number_format}}**" if value == best else f"{value:{number_format}}"
        for method, value in values.items()
    }


def score_table(records: Path) -> str:
    """The table in the README: the scores behind the chart, and every method's mean gain on all
    the matches and on the test matches alone."""

    scores, test_scores = read_scores(records / ALL_MATCHES), read_scores(records / TEST_MATCHES)
    columns = []
    for target in TARGETS:
        briers = {method: scores[method, target] for method in TABLE_ROWS}
        columns.append(table_column(briers, min(briers.values()), ".3f"))

    columns += [
        table_column(gains, max(gains.values()), "+.3f")
        for gains in (mean_gains(scores), mean_gains(test_scores))
    ]

    header = ["", *TARGETS.values(), "Mean gain", "… on the 41 test matches"]
    lines = [f"| {' | '.join(header)} |", "|---" * len(header) + "|"]
    for method, name in TABLE_ROWS.items():
        cells = [name, *(column.get(method, "") for column in columns)]
        lines.append(f"| {' | '.join(cells)} |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the README's results chart.")
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = parser.parse_args()

    improvements = read_improvements(args.records / ALL_MATCHES)
    for name, theme in THEMES.items():
        drawn = chart(theme, improvements)
        (args.out_dir / f"results-{name}.svg").write_text(drawn, encoding="utf-8")

    print(score_table(args.records))


if __name__ == "__main__":
    main()
