"""Proper scoring rules, calibration bins and a paired bootstrap for probabilistic forecasts.

Conventions
-----------
- ``probs`` is (n, C): one probability distribution per forecast; rows must sum to 1.
- ``y`` is (n,): the index of the class that actually happened.
- Scores are per forecast; lower is better. Average them yourself, or resample them
  with ``paired_bootstrap``.

Brier score (multi-class): sum over classes of (p_c - 1[y = c])^2, in [0, 2]. With two
classes this is twice the familiar binary Brier score (p - y)^2, so binary and
multi-class targets are scored the same way.

Log-loss: -ln p_y. Probabilities are floored at ``LOG_LOSS_FLOOR`` so that a single
impossible-looking event costs a large but finite amount; smoothed forecasts
(see ``prediction``) never get near the floor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

LOG_LOSS_FLOOR = 1e-15
ROW_SUM_TOLERANCE = 1e-9
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95


def _check(probs: NDArray[np.float64], y: NDArray[np.int64]) -> None:
    if probs.ndim != 2 or y.ndim != 1 or len(probs) != len(y):
        raise ValueError(f"expected probs (n, C) and y (n,), got {probs.shape} and {y.shape}")
    if len(y) and (y.min() < 0 or y.max() >= probs.shape[1]):
        raise ValueError(f"class indices must lie in [0, {probs.shape[1]})")
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=ROW_SUM_TOLERANCE):
        raise ValueError("each row of probs must sum to 1")


def one_hot(y: NDArray[np.int64], n_classes: int) -> NDArray[np.float64]:
    encoded = np.zeros((len(y), n_classes))
    encoded[np.arange(len(y)), y] = 1.0
    return encoded


def brier_scores(probs: NDArray[np.float64], y: NDArray[np.int64]) -> NDArray[np.float64]:
    """(n,) multi-class Brier score of each forecast."""

    _check(probs, y)
    scores: NDArray[np.float64] = ((probs - one_hot(y, probs.shape[1])) ** 2).sum(axis=1)
    return scores


def log_losses(probs: NDArray[np.float64], y: NDArray[np.int64]) -> NDArray[np.float64]:
    """(n,) negative log-probability given to what actually happened."""

    _check(probs, y)
    chosen = probs[np.arange(len(y)), y]
    losses: NDArray[np.float64] = -np.log(np.maximum(chosen, LOG_LOSS_FLOOR))
    return losses


@dataclass(frozen=True)
class CalibrationBins:
    """Reliability-diagram data for one class (one-vs-rest).

    Bins with no forecasts have count 0 and NaN means.
    """

    edges: NDArray[np.float64]  # (B + 1,) bin edges over [0, 1]
    mean_predicted: NDArray[np.float64]  # (B,) average forecast probability in the bin
    observed_rate: NDArray[np.float64]  # (B,) fraction of those forecasts where the class happened
    count: NDArray[np.int64]  # (B,)


def calibration_bins(
    probs: NDArray[np.float64], y: NDArray[np.int64], cls: int, n_bins: int = 10
) -> CalibrationBins:
    """Bin the forecast probability of class ``cls`` into equal-width bins."""

    _check(probs, y)
    predicted = probs[:, cls]
    hit = (y == cls).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(predicted, edges[1:-1]), 0, n_bins - 1)  # 1.0 goes in the last bin
    count = np.bincount(index, minlength=n_bins).astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_predicted = np.bincount(index, weights=predicted, minlength=n_bins) / count
        observed_rate = np.bincount(index, weights=hit, minlength=n_bins) / count

    return CalibrationBins(edges, mean_predicted, observed_rate, count)


@dataclass(frozen=True)
class BootstrapInterval:
    mean: float  # the observed mean difference
    low: float
    high: float
    n_resamples: int


def paired_bootstrap(
    scores_a: NDArray[np.float64],
    scores_b: NDArray[np.float64],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> BootstrapInterval:
    """Percentile interval for mean(scores_a - scores_b), resampling forecasts with replacement.

    Both methods are scored on the same forecasts, so the pairing removes the variance
    shared between them. Negative means A scores lower (better) than B.
    """

    if scores_a.shape != scores_b.shape or scores_a.ndim != 1 or len(scores_a) == 0:
        raise ValueError(
            f"expected two equal, non-empty 1-D arrays: {scores_a.shape}, {scores_b.shape}"
        )
    if not 0 < confidence < 1 or n_resamples < 1:
        raise ValueError("confidence must be in (0, 1) and n_resamples >= 1")

    differences = scores_a - scores_b
    rng = np.random.default_rng(seed)
    resampled = differences[
        rng.integers(0, len(differences), size=(n_resamples, len(differences)))
    ].mean(axis=1)

    tail = (1 - confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    return BootstrapInterval(float(differences.mean()), float(low), float(high), n_resamples)


def match_draws(
    n_matches: int, *, n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES, seed: int = 0
) -> NDArray[np.int64]:
    """(n_resamples, n_matches): how often each match is drawn in each resample, when
    ``n_matches`` matches are drawn with replacement."""

    if n_matches < 1 or n_resamples < 1:
        raise ValueError("need at least one match and one resample")

    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_matches, size=(n_resamples, n_matches))
    counts = np.zeros((n_resamples, n_matches), dtype=np.int64)
    np.add.at(counts, (np.arange(n_resamples)[:, None], drawn), 1)
    return counts


def match_totals(
    values: NDArray[np.float64], matches: Sequence[str], match_order: Sequence[str]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The sum of ``values`` over each match of ``match_order``, and how many each has."""

    if len(values) != len(matches):
        raise ValueError(f"{len(values)} values but {len(matches)} matches")

    index = {match: position for position, match in enumerate(match_order)}
    rows = np.array([index[match] for match in matches], dtype=np.int64)
    sums = np.bincount(rows, weights=values, minlength=len(match_order))
    counts = np.bincount(rows, minlength=len(match_order)).astype(np.float64)
    return sums, counts


def percentile_interval(
    observed: float, resampled: NDArray[np.float64], confidence: float = DEFAULT_CONFIDENCE
) -> BootstrapInterval:
    """The percentile interval of ``resampled`` statistics around the ``observed`` one."""

    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")

    tail = (1 - confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    return BootstrapInterval(observed, float(low), float(high), len(resampled))


def paired_match_bootstrap(
    scores_a: NDArray[np.float64],
    scores_b: NDArray[np.float64],
    matches: Sequence[str],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = 0,
) -> BootstrapInterval:
    """Percentile interval for mean(scores_a - scores_b), resampling whole matches with
    replacement: ``matches[i]`` is the match of forecast ``i``.

    Forecasts from one match share its players, tactics and conditions, so they are not
    independent; resampling matches keeps that dependence. Negative means A scores lower
    (better) than B.
    """

    if scores_a.shape != scores_b.shape or scores_a.ndim != 1 or len(scores_a) == 0:
        raise ValueError(
            f"expected two equal, non-empty 1-D arrays: {scores_a.shape}, {scores_b.shape}"
        )

    match_order = list(dict.fromkeys(matches))
    sums, counts = match_totals(scores_a - scores_b, matches, match_order)
    draws = match_draws(len(match_order), n_resamples=n_resamples, seed=seed)
    resampled = (draws @ sums) / (draws @ counts)

    observed = float((scores_a - scores_b).mean())
    return percentile_interval(observed, resampled, confidence)
