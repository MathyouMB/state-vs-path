"""Reads finished runs back: an evaluation run's result files and a benchmark's latencies, as
``evaluation``'s report rows."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from evaluation import ComparisonRow, FoldParameterRow, LatencyRow, ScoreRow

from .benchmark_files import RESULTS_FILE
from .evaluation_files import COMPARISONS_FILE, FOLD_PARAMETERS_FILE, SCORES_FILE
from .folders import RUN_FILE


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_scores(run_dir: Path) -> list[ScoreRow]:
    """The run's ``scores.csv``."""

    return [
        ScoreRow(
            target=row["target"],
            method=row["method"],
            k=int(row["k"]) if row["k"] else None,
            n=int(row["n"]),
            brier=float(row["brier"]),
            log_loss=float(row["log_loss"]),
        )
        for row in _rows(run_dir / SCORES_FILE)
    ]


def read_comparisons(run_dir: Path) -> list[ComparisonRow]:
    """The run's ``comparisons.csv``."""

    return [
        ComparisonRow(
            target=row["target"],
            metric=row["metric"],
            method=row["method"],
            baseline=row["baseline"],
            mean_diff=float(row["mean_diff"]),
            ci_low=float(row["ci_low"]),
            ci_high=float(row["ci_high"]),
        )
        for row in _rows(run_dir / COMPARISONS_FILE)
    ]


def read_fold_parameters(run_dir: Path) -> list[FoldParameterRow]:
    """The run's ``fold_parameters.csv``; none if it has no learned method that reports any."""

    path = run_dir / FOLD_PARAMETERS_FILE
    if not path.exists():
        return []

    return [
        FoldParameterRow(
            row["method"], row["held_out_match"], row["parameter"], float(row["value"])
        )
        for row in _rows(path)
    ]


def read_run(run_dir: Path) -> dict[str, Any]:
    """The run's ``run.json``: its settings, corpus and timings."""

    record: dict[str, Any] = json.loads((run_dir / RUN_FILE).read_text())
    return record


def read_latencies(benchmark_dir: Path) -> list[LatencyRow]:
    """A benchmark's latency per corpus size, for whole queries; its method and thread count
    come from its ``run.json``."""

    config = read_run(benchmark_dir)["config"]
    whole_queries = not config.get("prefix_frames") and not config.get("growing")
    if not whole_queries:
        return []

    return [
        LatencyRow(
            method=config["method"],
            size=int(row["size"]),
            latency_ms_median=float(row["latency_ms_median"]),
            latency_ms_p95=float(row["latency_ms_p95"]),
            build_seconds=float(row["build_seconds"]),
            index_bytes=int(row["index_bytes"]),
            threads=int(config["threads"]),
        )
        for row in _rows(benchmark_dir / RESULTS_FILE)
    ]
