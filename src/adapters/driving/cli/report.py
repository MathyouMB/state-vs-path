"""``stratalign report``: report-ready tables, figures and raw files from finished runs.

    stratalign report --evaluation outputs/evaluations/2026-12-11_02-00-56_end-state-temporal-ablation \\
        --benchmarks outputs/benchmarks/2026-12-11_*

Reads an evaluation (every run in it: all datasets and, when SoccerTrack was in it, the run
without it, D8) and any number of speed benchmarks, and writes into ``<evaluation>/report/``
(or ``--out``):

    report.md                    the tables, and the questions each comparison answers
    <run>/methods.csv            each method's Brier score and log-loss per target, their mean,
                                 the gain over the base rate, the relative improvement over
                                 ball-only DTW, and ranking time per query
    <run>/differences.csv        each question's paired difference per target and metric
    <run>/hybrid_weights.csv     the hybrid's weight chosen per held-out match, if it ran
    <run>/*.png                  the figures
    latency.csv                  each benchmark's latency per corpus size

Nothing is recomputed: everything comes from the runs' own files.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation import (
    AccuracyLatency,
    Answer,
    HybridWeights,
    LatencyRow,
    MethodSummary,
    accuracy_latency,
    answers,
    hybrid_weights,
    method_summaries,
)
from run_records import (
    METADATA_FILE,
    read_comparisons,
    read_fold_parameters,
    read_latencies,
    read_record,
    read_run,
    read_scores,
)
from visualization import report_figures

REPORT_DIR = "report"
DEFAULT_LATENCY_SIZE = 10_000  # about the size of the real corpus
FIGURE_DPI = 160
RANKING_TIME_NOTE = (
    "vs ball: (ball - method) / ball, so positive is better. ranking ms/query: the evaluation's "
    "ranking time per query in processor time (wall time x workers), per-fold fitting included, "
    "so not a search latency; the latency table is."
)


def add_parser(commands: Any) -> None:
    """Register ``report`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "report",
        help="tables, figures and raw files from a finished evaluation and benchmarks",
        description=(
            "Summarise a finished evaluation (and speed benchmarks) into report-ready "
            "tables, figures and CSV files. Nothing is recomputed."
        ),
    )

    parser.add_argument("--evaluation", type=Path, required=True, help="an evaluation folder")
    parser.add_argument(
        "--benchmarks", type=Path, nargs="*", default=[], help="speed benchmark folders"
    )

    parser.add_argument(
        "--latency-size",
        type=int,
        default=DEFAULT_LATENCY_SIZE,
        help=(
            "the benchmark corpus size whose latency is set against accuracy "
            f"(default: {DEFAULT_LATENCY_SIZE:,})"
        ),
    )

    parser.add_argument(
        "--out", type=Path, help=f"where to write (default: <evaluation>/{REPORT_DIR})"
    )
    parser.set_defaults(run=run)


@dataclass(frozen=True)
class RunReport:
    """One evaluation run's tables."""

    run_id: str
    folder: Path
    situations: int
    matches: int
    k: int
    summaries: list[MethodSummary]
    answered: list[Answer]
    weights: HybridWeights | None
    points: list[AccuracyLatency]


def run_report(
    run_id: str, folder: Path, latencies: Sequence[LatencyRow], latency_size: int
) -> RunReport:
    """Read one run's files and make its tables."""

    run = read_run(folder)
    config, corpus = run["config"], run["corpus"]
    ranking_seconds = run.get("ranking_seconds")
    scores = read_scores(folder)
    summaries = method_summaries(
        scores, config["k"], ranking_seconds, corpus["situations"], config["workers"]
    )

    return RunReport(
        run_id=run_id,
        folder=folder,
        situations=corpus["situations"],
        matches=sum(len(matches) for matches in corpus["matches"].values()),
        k=config["k"],
        summaries=summaries,
        answered=answers(read_comparisons(folder)),
        weights=hybrid_weights(read_fold_parameters(folder)),
        points=accuracy_latency(summaries, latencies, latency_size),
    )


def evaluation_runs(evaluation: Path) -> list[tuple[str, Path]]:
    """The evaluation's runs, by id, from its record (or the folder alone without one)."""

    record = read_record(evaluation, METADATA_FILE)
    if record is None or not record.get("runs"):
        return [("all", evaluation)]

    return [(run["id"], evaluation / run["folder"]) for run in record["runs"]]


def run(args: argparse.Namespace) -> int:
    out: Path = args.out or args.evaluation / REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)

    latencies = [row for folder in args.benchmarks for row in read_latencies(folder)]
    if latencies:
        _write_rows(
            out / "latency.csv", [_latency_row(row) for row in _by_method_and_size(latencies)]
        )

    reports = [
        run_report(run_id, folder, latencies, args.latency_size)
        for run_id, folder in evaluation_runs(args.evaluation)
    ]
    for report in reports:
        write_run_files(out / report.run_id, report, latencies)

    (out / "report.md").write_text(markdown(args.evaluation, reports, latencies))
    print(f"Wrote the report to {out}")
    return 0


def write_run_files(folder: Path, report: RunReport, latencies: Sequence[LatencyRow]) -> None:
    """The run's CSV files and figures."""

    folder.mkdir(parents=True, exist_ok=True)
    _write_rows(folder / "methods.csv", [_method_row(summary) for summary in report.summaries])

    comparisons = read_comparisons(report.folder)
    every_metric = answers(comparisons, "brier") + answers(comparisons, "log_loss")
    _write_rows(folder / "differences.csv", [_difference_row(answer) for answer in every_metric])

    if report.weights is not None:
        _write_rows(folder / "hybrid_weights.csv", _weight_rows(report.weights))

    figures = report_figures(
        report.summaries, report.answered, report.points, latencies, report.weights
    )
    for stem, figure in figures.items():
        figure.savefig(folder / f"{stem}.png", dpi=FIGURE_DPI)


def _method_row(summary: MethodSummary) -> dict[str, object]:
    return {
        "method": summary.method,
        **{f"brier_{target}": value for target, value in summary.brier.items()},
        **{f"log_loss_{target}": value for target, value in summary.log_loss.items()},
        "mean_brier": summary.mean_brier,
        "mean_log_loss": summary.mean_log_loss,
        "brier_gain_over_base_rate": summary.brier_gain,
        "brier_improvement_over_ball": summary.brier_improvement_over_ball,
        "log_loss_improvement_over_ball": summary.log_loss_improvement_over_ball,
        "ranking_ms_per_query": summary.ranking_ms_per_query,
    }


def _difference_row(answer: Answer) -> dict[str, object]:
    comparison = answer.comparison
    return {
        "question": answer.question.question,
        "isolates": answer.question.isolates,
        "method": comparison.method,
        "baseline": comparison.baseline,
        "target": comparison.target,
        "metric": comparison.metric,
        "mean_diff": comparison.mean_diff,
        "ci_low": comparison.ci_low,
        "ci_high": comparison.ci_high,
        "verdict": comparison.verdict,
    }


def _weight_rows(weights: HybridWeights) -> list[dict[str, object]]:
    return [
        {
            "end_state_weight": weight,
            "held_out_matches": weights.chosen.get(weight, 0),
            "mean_validation_brier": score,
        }
        for weight, score in weights.validation_brier.items()
    ]


def _latency_row(row: LatencyRow) -> dict[str, object]:
    return {
        "method": row.method,
        "size": row.size,
        "latency_ms_median": row.latency_ms_median,
        "latency_ms_p95": row.latency_ms_p95,
        "build_seconds": row.build_seconds,
        "index_mb": row.index_bytes / 1e6,
        "threads": row.threads,
    }


def _by_method_and_size(rows: Sequence[LatencyRow]) -> list[LatencyRow]:
    return sorted(rows, key=lambda row: (row.method, row.size))


def _write_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Rows as CSV, the first row's keys as the header; None is written as an empty cell."""

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows({k: "" if v is None else v for k, v in row.items()} for row in rows)


def _percent(value: float | None) -> str:
    return "" if value is None else f"{value:+.1%}"


def markdown(
    evaluation: Path, reports: Sequence[RunReport], latencies: Sequence[LatencyRow]
) -> str:
    """The report's tables as Markdown."""

    lines = [f"# Report: {evaluation.name}", ""]
    for report in reports:
        lines += _run_heading(report) + _methods_table(report) + _questions_table(report)
        lines += _weights_sentence(report.weights)

    if latencies:
        lines += _latency_table(latencies)

    return "\n".join(lines)


def _run_heading(report: RunReport) -> list[str]:
    counts = f"{report.matches} matches, {report.situations:,} situations, k = {report.k}"
    return [f"## Run `{report.run_id}`: {counts}", ""]


def _methods_table(report: RunReport) -> list[str]:
    """Each method's scores per target, best mean Brier gain first."""

    targets = list(report.summaries[0].brier)
    per_target = " | ".join(f"{target} Brier / log-loss" for target in targets)
    rest = "mean Brier gain | vs ball (Brier) | vs ball (log-loss) | ranking ms/query"
    lines = [f"| method | {per_target} | {rest} |", "|---" * (len(targets) + 5) + "|"]

    for s in sorted(report.summaries, key=lambda s: -s.brier_gain):
        cells = " | ".join(f"{s.brier[t]:.4f} / {s.log_loss[t]:.3f}" for t in targets)
        ranking = "" if s.ranking_ms_per_query is None else f"{s.ranking_ms_per_query:.0f}"
        improvements = (
            f"{_percent(s.brier_improvement_over_ball)} | "
            f"{_percent(s.log_loss_improvement_over_ball)}"
        )
        lines.append(f"| {s.method} | {cells} | {s.brier_gain:+.4f} | {improvements} | {ranking} |")

    return [*lines, "", RANKING_TIME_NOTE, ""]


def _questions_table(report: RunReport) -> list[str]:
    """Each question's Brier comparison per target."""

    lines = [
        "| question | comparison | target | Brier difference (95% CI) | verdict |",
        "|---|---|---|---|---|",
    ]
    for answer in report.answered:
        c = answer.comparison
        interval = f"{c.mean_diff:+.4f} ({c.ci_low:+.4f}, {c.ci_high:+.4f})"
        compared = f"{c.method} vs {c.baseline}"
        lines.append(
            f"| {answer.question.question} | {compared} | {c.target} | {interval} | {c.verdict} |"
        )

    return [*lines, ""]


def _weights_sentence(weights: HybridWeights | None) -> list[str]:
    if weights is None:
        return []

    chosen = ", ".join(f"{weight:g}: {count}" for weight, count in weights.chosen.items())
    end_state, dtw = weights.median_spreads
    median = f"median {weights.median_weight:g}"
    spreads = f"median spreads {end_state:.3f} (end state) and {dtw:.3f} (DTW)"

    sentence = f"Hybrid end-state weight chosen per held-out match ({chosen}); {median}, {spreads}."
    return [sentence, ""]


def _latency_table(latencies: Sequence[LatencyRow]) -> list[str]:
    lines = [
        "## Latency (exact index, one query at a time)",
        "",
        "| method | situations | median ms | p95 ms | build s | index MB | threads |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in _by_method_and_size(latencies):
        timing = f"{r.latency_ms_median:.1f} | {r.latency_ms_p95:.1f} | {r.build_seconds:.0f}"
        lines.append(
            f"| {r.method} | {r.size:,} | {timing} | {r.index_bytes / 1e6:.0f} | {r.threads} |"
        )

    return [*lines, ""]
