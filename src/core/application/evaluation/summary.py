"""Report tables from an evaluation's and a benchmark's result rows: accuracy, the isolated
differences, the hybrid's weights, and accuracy against latency.

Everything here works on plain rows, as ``run_records`` reads them back from ``scores.csv``,
``comparisons.csv``, ``fold_parameters.csv`` and a benchmark's ``results.csv``, so a report can
be made from any finished evaluation. ``stratalign report`` writes the tables and their figures.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .methods import (
    BALL,
    END_STATE_DTW,
    END_STATE_HYBRID,
    END_STATE_PER_FOLD,
    INTERACTION,
    MULTI_AGENT,
)
from .report import BASE

BRIER, LOG_LOSS = "brier", "log_loss"
END_STATE_WEIGHT = "end_state_weight"
SPREADS = ("end_state_spread", "dtw_spread")


@dataclass(frozen=True)
class ScoreRow:
    """One row of ``scores.csv``: a method's mean scores for one target at one k (None for
    the base rate and the classifiers, whose forecasts do not depend on k)."""

    target: str
    method: str
    k: int | None
    n: int
    brier: float
    log_loss: float


@dataclass(frozen=True)
class ComparisonRow:
    """One row of ``comparisons.csv``: method minus baseline, mean and 95% interval."""

    target: str
    metric: str
    method: str
    baseline: str
    mean_diff: float
    ci_low: float
    ci_high: float

    @property
    def verdict(self) -> str:
        if self.ci_high < 0:
            return "better"
        if self.ci_low > 0:
            return "worse"
        return "no clear difference"


@dataclass(frozen=True)
class FoldParameterRow:
    """One row of ``fold_parameters.csv``."""

    method: str
    held_out_match: str
    parameter: str
    value: float


@dataclass(frozen=True)
class LatencyRow:
    """One method's query latency at one corpus size, from a benchmark's ``results.csv``."""

    method: str
    size: int
    latency_ms_median: float
    latency_ms_p95: float
    build_seconds: float
    index_bytes: int
    threads: int


@dataclass(frozen=True)
class MethodSummary:
    """A method's accuracy at the primary k, per target and averaged over the targets.

    ``brier_gain`` is the base rate's mean Brier score minus the method's; the improvements
    over ball are relative: (ball - method) / ball, so 0.05 is 5% lower than ball's.
    ``ranking_ms_per_query`` is the evaluation's ranking time per query in processor time
    (wall seconds times workers), fitting included, or None without it.
    """

    method: str
    brier: dict[str, float]
    log_loss: dict[str, float]
    mean_brier: float
    mean_log_loss: float
    brier_gain: float
    brier_improvement_over_ball: float | None
    log_loss_improvement_over_ball: float | None
    ranking_ms_per_query: float | None


@dataclass(frozen=True)
class Question:
    """A question the evaluation answers by one planned comparison: ``method`` against
    ``baseline``, which differ in one thing only."""

    question: str
    isolates: str
    method: str
    baseline: str


QUESTIONS = (
    Question("Does player context improve prediction?", "player context", MULTI_AGENT, BALL),
    Question(
        "Do player interactions improve prediction?",
        "player interactions",
        INTERACTION,
        MULTI_AGENT,
    ),
    Question(
        "Does temporal alignment improve prediction when the features are identical?",
        "temporal alignment",
        END_STATE_DTW,
        END_STATE_PER_FOLD,
    ),
    Question(
        "Does combining temporal history with the current tactical state improve prediction?",
        "historical movement added to the end state",
        END_STATE_HYBRID,
        END_STATE_PER_FOLD,
    ),
    Question(
        "Does the current tactical state add to temporal history?",
        "the end state added to the history",
        END_STATE_HYBRID,
        END_STATE_DTW,
    ),
)


@dataclass(frozen=True)
class Answer:
    """A question's comparison for one target and metric."""

    question: Question
    comparison: ComparisonRow


def method_summaries(
    scores: Sequence[ScoreRow],
    k: int,
    ranking_seconds: Mapping[str, float] | None = None,
    situations: int | None = None,
    workers: int | None = None,
) -> list[MethodSummary]:
    """Every method's ``MethodSummary`` at k, in the order of ``scores``, base rate first. A
    method without a score for every target is left out."""

    at_k = [row for row in scores if row.k in (None, k)]
    targets = list(dict.fromkeys(row.target for row in at_k))
    by_key = {(row.method, row.target): row for row in at_k}
    methods = [
        method
        for method in dict.fromkeys(row.method for row in at_k)
        if all((method, target) in by_key for target in targets)
    ]

    means = {
        (method, metric): float(
            np.mean([getattr(by_key[method, target], metric) for target in targets])
        )
        for method in methods
        for metric in (BRIER, LOG_LOSS)
    }

    def improvement(method: str, metric: str) -> float | None:
        if BALL not in methods:
            return None
        return (means[BALL, metric] - means[method, metric]) / means[BALL, metric]

    return [
        MethodSummary(
            method=method,
            brier={target: by_key[method, target].brier for target in targets},
            log_loss={target: by_key[method, target].log_loss for target in targets},
            mean_brier=means[method, BRIER],
            mean_log_loss=means[method, LOG_LOSS],
            brier_gain=means[BASE, BRIER] - means[method, BRIER],
            brier_improvement_over_ball=improvement(method, BRIER),
            log_loss_improvement_over_ball=improvement(method, LOG_LOSS),
            ranking_ms_per_query=_ms_per_query(method, ranking_seconds, situations, workers),
        )
        for method in methods
    ]


def _ms_per_query(
    method: str,
    ranking_seconds: Mapping[str, float] | None,
    situations: int | None,
    workers: int | None,
) -> float | None:
    if not ranking_seconds or method not in ranking_seconds or not situations or not workers:
        return None

    return ranking_seconds[method] * workers / situations * 1e3


def answers(comparisons: Iterable[ComparisonRow], metric: str = BRIER) -> list[Answer]:
    """Each of ``QUESTIONS``' comparisons in ``comparisons``, per target, for one metric; a
    question whose methods were not both evaluated is left out."""

    rows = [row for row in comparisons if row.metric == metric]
    return [
        Answer(question, row)
        for question in QUESTIONS
        for row in rows
        if (row.method, row.baseline) == (question.method, question.baseline)
    ]


@dataclass(frozen=True)
class HybridWeights:
    """What the hybrid's validation chose over the folds."""

    chosen: dict[float, int]  # end-state weight -> how many held-out matches chose it
    median_weight: float
    median_spreads: tuple[float, float]  # end-state part, DTW part
    validation_brier: dict[float, float]  # weight -> mean validation score over the folds


def hybrid_weights(
    rows: Iterable[FoldParameterRow], method: str = END_STATE_HYBRID
) -> HybridWeights | None:
    """The hybrid's chosen weights and spreads over the folds, or None if it did not run."""

    by_match: dict[str, dict[str, float]] = {}
    for row in rows:
        if row.method == method:
            by_match.setdefault(row.held_out_match, {})[row.parameter] = row.value

    if not by_match:
        return None

    weights = [fitted[END_STATE_WEIGHT] for fitted in by_match.values()]
    prefix = "validation_brier:"

    tried = sorted(
        {
            float(name.removeprefix(prefix))
            for f in by_match.values()
            for name in f
            if name.startswith(prefix)
        }
    )
    return HybridWeights(
        chosen=dict(sorted(Counter(weights).items())),
        median_weight=float(np.median(weights)),
        median_spreads=(
            float(np.median([fitted[SPREADS[0]] for fitted in by_match.values()])),
            float(np.median([fitted[SPREADS[1]] for fitted in by_match.values()])),
        ),
        validation_brier={
            weight: float(np.mean([f[f"{prefix}{weight:g}"] for f in by_match.values()]))
            for weight in tried
        },
    )


@dataclass(frozen=True)
class AccuracyLatency:
    """One method's accuracy beside its query latency at one corpus size."""

    method: str
    brier_gain: float
    brier_improvement_over_ball: float | None
    size: int
    latency_ms_median: float


def accuracy_latency(
    summaries: Iterable[MethodSummary], latencies: Iterable[LatencyRow], size: int
) -> list[AccuracyLatency]:
    """The methods with both a summary and a latency at ``size``."""

    at_size = {row.method: row for row in latencies if row.size == size}
    return [
        AccuracyLatency(
            summary.method,
            summary.brier_gain,
            summary.brier_improvement_over_ball,
            size,
            at_size[summary.method].latency_ms_median,
        )
        for summary in summaries
        if summary.method in at_size
    ]
