"""The files of a state-versus-path run (``evaluation.state_versus_path``): ``grid.csv``,
``tables.md`` and ``sanity.json``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from evaluation import (
    BASE,
    CELLS,
    GRID,
    REFERENCE_METHOD,
    FramesRead,
    GridResult,
    MethodComparison,
    gain_table,
)

GRID_FILE = "grid.csv"
TABLES_FILE = "tables.md"
SANITY_FILE = "sanity.json"
MEAN = "mean"
GRID_COLUMNS = (
    "method",
    "similarity",
    "temporal",
    "target",
    "forecasts",
    "base_rate_brier",
    "retrieval_brier",
    "brier_gain",
)
TARGET_TITLES = {
    "next_action": "Next-action",
    "possession_end": "Possession-end",
    "final_third": "Final-third",
}


def write_state_versus_path(
    result: GridResult,
    frames: Sequence[FramesRead],
    comparisons: Sequence[MethodComparison],
    corpus_summary: str,
    output_dir: Path,
) -> list[Path]:
    """Write the run's files to ``output_dir``; returns their paths.

    grid.csv      every method's and the base rate's mean Brier score and gain, by target,
                  and each method's mean gain over the targets
    tables.md     the grid's tables of gains, the raw Brier scores and the sanity check
    sanity.json   the frames each cell reads, and the compared methods' agreement
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    written = [output_dir / GRID_FILE, output_dir / TABLES_FILE, output_dir / SANITY_FILE]

    write_grid_csv(written[0], result)
    written[1].write_text(tables(result, comparisons, corpus_summary))

    sanity = {
        "frames": [asdict(read) for read in frames],
        "comparisons": [asdict(comparison) for comparison in comparisons],
        "seconds": result.seconds,
    }
    written[2].write_text(json.dumps(sanity, indent=2) + "\n")
    return written


def write_grid_csv(path: Path, result: GridResult) -> None:
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(GRID_COLUMNS)

        for method in [BASE, *result.methods]:
            similarity, temporal = CELLS.get(method, (method, ""))
            for target, scored in result.scored.items():
                writer.writerow(
                    [
                        method,
                        similarity,
                        temporal,
                        target,
                        len(scored[method].brier),
                        repr(result.brier(target, BASE)),
                        repr(result.brier(target, method)),
                        repr(result.gain(target, method)),
                    ]
                )

            mean_gain = 0.0 if method == BASE else result.mean_gain(method)
            writer.writerow([method, similarity, temporal, MEAN, "", "", "", repr(mean_gain)])


def tables(result: GridResult, comparisons: Sequence[MethodComparison], corpus_summary: str) -> str:
    """The run's tables in markdown: the four tables of gains, the raw Brier scores, the
    end-state reference and the sanity check."""

    sections = [f"# State versus path: Brier gain, k = {result.k}\n\n{corpus_summary}"]
    sections.append(f"## 1. Mean Brier gain across the three targets\n\n{gain_table(result, None)}")
    for number, target in enumerate(result.scored, start=2):
        title = TARGET_TITLES.get(target, target)
        sections.append(f"## {number}. {title} Brier gain\n\n{gain_table(result, target)}")

    sections.append(_raw_brier(result))
    if REFERENCE_METHOD in result.rankings:
        sections.append(_end_state(result))

    if comparisons:
        sections.append(_sanity(comparisons))

    return "\n\n".join(sections) + "\n"


def _raw_brier(result: GridResult) -> str:
    targets = list(result.scored)
    rows = [
        "## Raw Brier scores (lower is better)",
        "",
        "| method | " + " | ".join(targets) + " |",
        "|---" * (len(targets) + 1) + "|",
    ]

    for method in [BASE, *(cell for cell in GRID if cell in result.rankings)]:
        scores = " | ".join(f"{result.brier(target, method):.5f}" for target in targets)
        rows.append(f"| {method} | {scores} |")

    forecasts = " | ".join(str(len(result.scored[target][BASE].brier)) for target in targets)
    rows.append(f"| forecasts scored | {forecasts} |")
    return "\n".join(rows)


def _end_state(result: GridResult) -> str:
    targets = list(result.scored)
    gains = " | ".join(f"{result.gain(target, REFERENCE_METHOD):+.5f}" for target in targets)
    briers = " | ".join(f"{result.brier(target, REFERENCE_METHOD):.5f}" for target in targets)

    return "\n".join(
        [
            "## Reference: the 37-feature `end_state` distance, same protocol",
            "",
            "| | " + " | ".join(targets) + " | mean gain |",
            "|---" * (len(targets) + 2) + "|",
            f"| Brier gain | {gains} | {result.mean_gain(REFERENCE_METHOD):+.5f} |",
            f"| Brier score | {briers} | |",
        ]
    )


def _sanity(comparisons: Sequence[MethodComparison]) -> str:
    rows = [
        "## Sanity check: do neighbouring settings retrieve different precedents?",
        "",
        (
            "| first | second | mean gains | identical top-k sets | mean top-k overlap | "
            "identical distances | distance rank correlation | identical forecasts |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]

    for comparison in comparisons:
        first_gain, second_gain = comparison.mean_gains
        identical_forecasts = min(
            agreement.identical for agreement in comparison.forecasts.values()
        )

        rows.append(
            f"| {comparison.first} | {comparison.second} "
            f"| {first_gain:+.6f} / {second_gain:+.6f} "
            f"| {comparison.neighbours.identical_sets:.1%} "
            f"| {comparison.neighbours.mean_overlap:.1%} "
            f"| {comparison.distances.identical:.1%} "
            f"| {comparison.distances.rank_correlation:.4f} "
            f"| {identical_forecasts:.1%} |"
        )

    return "\n".join(rows)
