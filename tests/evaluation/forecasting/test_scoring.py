import math
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from evaluation.forecasting.scoring import (
    LOG_LOSS_FLOOR,
    brier_scores,
    calibration_bins,
    log_losses,
    paired_bootstrap,
)

Score = Callable[[NDArray[np.float64], NDArray[np.int64]], NDArray[np.float64]]


def arr(rows: object) -> NDArray[np.float64]:
    return np.array(rows, dtype=np.float64)


def idx(values: list[int]) -> NDArray[np.int64]:
    return np.array(values, dtype=np.int64)


# --- Brier ----------------------------------------------------------------------------


def test_brier_perfect_worst_and_uniform() -> None:
    probs = arr([[1, 0, 0], [1, 0, 0], [0.5, 0.5, 0]])

    scores = brier_scores(probs, idx([0, 1, 0]))

    np.testing.assert_allclose(scores, [0.0, 2.0, 0.5])


def test_brier_of_two_classes_is_twice_binary_brier() -> None:
    p = 0.7

    (score,) = brier_scores(arr([[1 - p, p]]), idx([1]))

    assert score == pytest.approx(2 * (p - 1) ** 2)


def test_brier_is_proper() -> None:
    """Reporting the true distribution minimises expected Brier score."""
    truth = arr([0.6, 0.3, 0.1])

    def expected(report: NDArray[np.float64]) -> float:
        return float(truth @ brier_scores(np.tile(report, (3, 1)), idx([0, 1, 2])))

    for report in ([1.0, 0.0, 0.0], [0.5, 0.4, 0.1], [1 / 3] * 3, [0.6, 0.2, 0.2]):
        assert expected(truth) < expected(arr(report))


# --- log-loss ---------------------------------------------------------------------------


def test_log_loss_values() -> None:
    probs = arr([[1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]])

    losses = log_losses(probs, idx([0, 3]))

    np.testing.assert_allclose(losses, [0.0, math.log(4)])


def test_log_loss_of_impossible_outcome_is_large_but_finite() -> None:
    (loss,) = log_losses(arr([[1, 0]]), idx([1]))

    assert loss == pytest.approx(-math.log(LOG_LOSS_FLOOR))


def test_log_loss_is_proper() -> None:
    truth = arr([0.2, 0.8])

    def expected(report: NDArray[np.float64]) -> float:
        return float(truth @ log_losses(np.tile(report, (2, 1)), idx([0, 1])))

    for report in ([0.5, 0.5], [0.1, 0.9], [0.3, 0.7]):
        assert expected(truth) < expected(arr(report))


# --- validation ---------------------------------------------------------------------------


@pytest.mark.parametrize("score", [brier_scores, log_losses])
@pytest.mark.parametrize(
    ("probs", "y", "message"),
    [
        ([[0.5, 0.4]], [0], "sum to 1"),
        ([[1.2, -0.2]], [0], "non-negative"),
        ([[0.5, 0.5]], [2], "class indices"),
        ([[0.5, 0.5]], [0, 1], "expected probs"),
    ],
)
def test_invalid_forecasts_are_rejected(
    score: Score, probs: list[list[float]], y: list[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        score(arr(probs), idx(y))


# --- calibration -----------------------------------------------------------------------------


def test_calibration_bins() -> None:
    p_pos = [0.05, 0.08, 0.55, 0.95, 1.0]
    probs = arr([[1 - p, p] for p in p_pos])

    bins = calibration_bins(probs, idx([0, 1, 1, 1, 0]), cls=1, n_bins=10)

    np.testing.assert_array_equal(bins.count, [2, 0, 0, 0, 0, 1, 0, 0, 0, 2])  # p = 1 -> last bin
    assert bins.mean_predicted[0] == pytest.approx(0.065)
    assert bins.observed_rate[0] == pytest.approx(0.5)
    assert bins.observed_rate[9] == pytest.approx(0.5)
    assert np.isnan(bins.mean_predicted[1]) and np.isnan(bins.observed_rate[1])
    np.testing.assert_allclose(bins.edges, np.linspace(0, 1, 11))


# --- paired bootstrap -------------------------------------------------------------------------


def test_bootstrap_of_identical_scores_is_zero() -> None:
    a = arr([0.1, 0.5, 0.9, 0.3])

    ci = paired_bootstrap(a, a.copy())

    assert (ci.mean, ci.low, ci.high) == (0.0, 0.0, 0.0)
    assert not ci.excludes_zero()


def test_bootstrap_of_constant_difference_is_that_difference() -> None:
    a = arr([0.2, 0.4, 0.6])

    ci = paired_bootstrap(a - 0.1, a)

    assert ci.mean == pytest.approx(-0.1)
    assert ci.low == pytest.approx(-0.1) and ci.high == pytest.approx(-0.1)
    assert ci.excludes_zero()


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.random(200), rng.random(200)

    first, second = paired_bootstrap(a, b, seed=3), paired_bootstrap(a, b, seed=3)

    assert first == second
    assert first.low < first.mean < first.high


def test_bootstrap_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="equal"):
        paired_bootstrap(arr([0.1, 0.2]), arr([0.1]))
