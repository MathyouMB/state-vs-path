"""The files of one evaluation run: ``scores.csv``, ``comparisons.csv``, ``calibration.png`` and
``run.json``. ``evaluation`` computes the result and knows nothing about them.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from evaluation import BASE, Comparison, EvaluationResult, Scored, TargetResult, calibration_bins
from visualization import ReliabilityCurve, calibration_figure

from .folders import ALL_RUN_ID

CALIBRATION_TARGET = "final_third"
CALIBRATION_BINS = 10
CALIBRATION_DPI = 130


def write_result(result: EvaluationResult, output_dir: Path) -> list[Path]:
    """Write the run's files to ``output_dir``; returns their paths.

    scores.csv        mean Brier / log-loss per target, method and k
    comparisons.csv   paired-bootstrap 95% intervals at the primary k
    calibration.png   reliability diagrams for the final-third target (if evaluated)
    run.json          the settings, the corpus, the ranking time per method and the
                      fitting time per classifier
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    written = [output_dir / "scores.csv", output_dir / "comparisons.csv"]
    write_scores_csv(
        written[0], {name: target_result.by_k for name, target_result in result.targets.items()}
    )
    write_comparisons_csv(
        written[1],
        {name: target_result.comparisons for name, target_result in result.targets.items()},
    )

    if CALIBRATION_TARGET in result.targets:
        path = output_dir / "calibration.png"
        figure = _draw_calibration(result.targets[CALIBRATION_TARGET], result.config.k)
        figure.savefig(path, dpi=CALIBRATION_DPI)
        written.append(path)

    path = output_dir / "run.json"
    path.write_text(json.dumps(_run_record(result), indent=2) + "\n")
    written.append(path)
    return written


def write_scores_csv(path: Path, results: Mapping[str, Mapping[int, Mapping[str, Scored]]]) -> None:
    """Mean Brier score and log-loss per target, method and k (k blank for the base rate)."""

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "method", "k", "n", "brier", "log_loss"])
        for target, by_k in results.items():
            for k, scored in by_k.items():
                for method, scores in scored.items():
                    k_value = "" if method == BASE else k
                    writer.writerow(
                        [
                            target,
                            method,
                            k_value,
                            len(scores.brier),
                            scores.brier.mean(),
                            scores.log_loss.mean(),
                        ]
                    )


def write_comparisons_csv(path: Path, compared: Mapping[str, Sequence[Comparison]]) -> None:
    """Every planned comparison's mean difference and 95% interval, per target."""

    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["target", "metric", "method", "baseline", "mean_diff", "ci_low", "ci_high"]
        )
        for target, rows in compared.items():
            for comparison in rows:
                writer.writerow(
                    [
                        target,
                        comparison.metric,
                        comparison.method,
                        comparison.baseline,
                        comparison.interval.mean,
                        comparison.interval.low,
                        comparison.interval.high,
                    ]
                )


def _draw_calibration(target_result: TargetResult, k: int) -> Figure:
    """Each method's reliability diagram at ``k``, for the target's last class."""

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


def _run_record(result: EvaluationResult) -> dict[str, Any]:
    corpus = result.corpus
    by_dataset = Counter(corpus.datasets[situation.match_id] for situation in corpus.situations)
    return {
        "config": asdict(result.config),
        "corpus": {
            "matches": {
                dataset: sorted(
                    match
                    for match, match_dataset in corpus.datasets.items()
                    if match_dataset == dataset
                )
                for dataset in dict.fromkeys(corpus.datasets.values())
            },
            "situations": len(corpus.situations),
            "situations_by_dataset": dict(by_dataset),
            "excluded": dict(corpus.excluded.most_common()),
        },
        "ranking_seconds": {
            method: round(seconds, 1) for method, seconds in result.ranking_seconds.items()
        },
        "classifier_seconds": {
            name: round(seconds, 1) for name, seconds in result.classifier_seconds.items()
        },
    }


def run_summary(run_id: str, result: EvaluationResult) -> dict[str, Any]:
    """One finished run, for the ``runs`` list of ``evaluation.json``."""

    return {
        "id": run_id or ALL_RUN_ID,
        "folder": run_id or ".",
        "matches": len(result.corpus.matches),
        "situations": len(result.corpus.situations),
        "ranking_seconds": round(sum(result.ranking_seconds.values()), 1),
    }
