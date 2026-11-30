"""Scores, planned comparisons, and their outputs (CSV files and text tables).

Planned comparisons (docs/decisions.md, D6), at the primary k:

- every method against the base rate;
- every method against ball-only retrieval (StratAlign 1.0);
- every interaction ablation against the full interaction distance;
- every retrieval method against each classifier baseline (``classifiers``).

Each is a paired bootstrap interval on the mean score difference, for Brier score and
log-loss. A negative difference means the method scores lower, i.e. better.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.situation import SituationKey

from .forecasting.scoring import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    BootstrapInterval,
    brier_scores,
    log_losses,
    paired_bootstrap,
)
from .methods import ABLATIONS, BALL
from .protocol import Forecasts, Rankings, Target, base_rate_forecasts, precedent_forecasts

BASE = "base_rate"
METRICS = ("brier", "log_loss")


@dataclass(frozen=True)
class Scored:
    """One method's forecasts for one target and k, with each forecast's scores."""

    forecasts: Forecasts
    brier: NDArray[np.float64]
    log_loss: NDArray[np.float64]


class Comparison(NamedTuple):
    metric: str
    method: str
    baseline: str
    interval: BootstrapInterval


def score(forecasts: Forecasts) -> Scored:
    return Scored(
        forecasts,
        brier_scores(forecasts.probs, forecasts.y),
        log_losses(forecasts.probs, forecasts.y),
    )


def forecast_all(
    target: Target,
    rankings: Mapping[str, Rankings],
    keys: Sequence[SituationKey],
    k: int,
    prior_strength: float,
    classified: Mapping[str, Scored] | None = None,
) -> dict[str, Scored]:
    """The base rate, every method's precedent forecasts and the ``classified`` forecasts
    (which do not depend on k), scored; base rate first, classifiers last."""

    scored = {BASE: score(base_rate_forecasts(target, keys))}
    for method, ranked in rankings.items():
        scored[method] = score(precedent_forecasts(target, ranked, k, prior_strength))
    scored.update(classified or {})
    for method in scored:
        if scored[method].forecasts.keys != scored[BASE].forecasts.keys:
            raise RuntimeError(f"{method}: forecasts cover different situations than the base rate")
    return scored


def comparisons(
    scored: Mapping[str, Scored],
    *,
    classifiers: Sequence[str] = (),
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> list[Comparison]:
    """Every planned comparison among the methods present in ``scored``.

    ``classifiers`` names the classifier baselines in ``scored``; every other method
    except the base rate is a retrieval method.
    """

    retrieval = [method for method in scored if method != BASE and method not in classifiers]
    planned = [(method, BASE) for method in scored if method != BASE]
    planned += [
        (method, BALL) for method in scored if method not in (BASE, BALL) and BALL in scored
    ]
    planned += [
        (method, base) for method, base in ABLATIONS.items() if method in scored and base in scored
    ]
    planned += [
        (method, classifier)
        for classifier in classifiers
        if classifier in scored
        for method in retrieval
    ]
    compared = []
    for method, baseline in planned:
        for metric in METRICS:
            method_scores, baseline_scores = (
                getattr(scored[method], metric),
                getattr(scored[baseline], metric),
            )
            interval = paired_bootstrap(
                method_scores, baseline_scores, n_resamples=n_resamples, seed=seed
            )
            compared.append(Comparison(metric, method, baseline, interval))
    return compared


def verdict(interval: BootstrapInterval) -> str:
    if interval.high < 0:
        return "better"
    if interval.low > 0:
        return "worse"
    return "no clear difference"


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


def format_table(target: Target, by_k: Mapping[int, Mapping[str, Scored]], primary_k: int) -> str:
    """Mean scores at the primary k, and Brier score at every k, one row per method."""

    primary = by_k[primary_k]
    n = len(primary[BASE].forecasts.keys)
    counts = Counter(target.classes[label] for label in primary[BASE].forecasts.y)
    lines = [f"\n== {target.name}  (n = {n}; {dict(counts)})"]
    lines.append(
        f"  {'method':<30}{'Brier':>8}{'log-loss':>10}   Brier by k "
        + " ".join(f"{k:>6}" for k in by_k)
    )
    for method in primary:
        row = primary[method]
        by_k_brier = " ".join(f"{by_k[k][method].brier.mean():>6.3f}" for k in by_k)
        lines.append(
            f"  {method:<30}{row.brier.mean():>8.3f}{row.log_loss.mean():>10.3f}   "
            f"{'':<10} {by_k_brier}"
        )
    return "\n".join(lines)


def format_comparisons(compared: Sequence[Comparison]) -> str:
    """The Brier comparisons, one line each, with a plain-words verdict."""

    return "\n".join(
        f"     {comparison.method:<30} vs {comparison.baseline:<12} "
        f"Brier diff {comparison.interval.mean:+.4f} "
        f"[{comparison.interval.low:+.4f}, {comparison.interval.high:+.4f}]  "
        f"{verdict(comparison.interval)}"
        for comparison in compared
        if comparison.metric == "brier"
    )
