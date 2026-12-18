import math
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from evaluation import calibration_bins, match_draws, match_totals, paired_match_bootstrap
from evaluation.scoring import (
    LOG_LOSS_FLOOR,
    brier_scores,
    log_losses,
    paired_bootstrap,
)

Score = Callable[[NDArray[np.float64], NDArray[np.int64]], NDArray[np.float64]]


def float_array(rows: object) -> NDArray[np.float64]:
    return np.array(rows, dtype=np.float64)


def label_array(values: list[int]) -> NDArray[np.int64]:
    return np.array(values, dtype=np.int64)


def test_brier_perfect_worst_and_uniform() -> None:
    probs = float_array([[1, 0, 0], [1, 0, 0], [0.5, 0.5, 0]])

    scores = brier_scores(probs, label_array([0, 1, 0]))

    np.testing.assert_allclose(scores, [0.0, 2.0, 0.5])


def test_brier_of_two_classes_is_twice_binary_brier() -> None:
    p = 0.7

    (score,) = brier_scores(float_array([[1 - p, p]]), label_array([1]))

    assert score == pytest.approx(2 * (p - 1) ** 2)


def test_brier_is_proper() -> None:
    """Reporting the true distribution minimises expected Brier score."""
    truth = float_array([0.6, 0.3, 0.1])

    def expected(report: NDArray[np.float64]) -> float:
        return float(truth @ brier_scores(np.tile(report, (3, 1)), label_array([0, 1, 2])))

    for report in ([1.0, 0.0, 0.0], [0.5, 0.4, 0.1], [1 / 3] * 3, [0.6, 0.2, 0.2]):
        assert expected(truth) < expected(float_array(report))


def test_log_loss_values() -> None:
    probs = float_array([[1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25]])

    losses = log_losses(probs, label_array([0, 3]))

    np.testing.assert_allclose(losses, [0.0, math.log(4)])


def test_log_loss_of_impossible_outcome_is_large_but_finite() -> None:
    (loss,) = log_losses(float_array([[1, 0]]), label_array([1]))

    assert loss == pytest.approx(-math.log(LOG_LOSS_FLOOR))


def test_log_loss_is_proper() -> None:
    truth = float_array([0.2, 0.8])

    def expected(report: NDArray[np.float64]) -> float:
        return float(truth @ log_losses(np.tile(report, (2, 1)), label_array([0, 1])))

    for report in ([0.5, 0.5], [0.1, 0.9], [0.3, 0.7]):
        assert expected(truth) < expected(float_array(report))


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
        score(float_array(probs), label_array(y))


def test_calibration_bins() -> None:
    p_pos = [0.05, 0.08, 0.55, 0.95, 1.0]
    probs = float_array([[1 - p, p] for p in p_pos])

    bins = calibration_bins(probs, label_array([0, 1, 1, 1, 0]), cls=1, n_bins=10)

    np.testing.assert_array_equal(bins.count, [2, 0, 0, 0, 0, 1, 0, 0, 0, 2])  # p = 1 -> last bin
    assert bins.mean_predicted[0] == pytest.approx(0.065)
    assert bins.observed_rate[0] == pytest.approx(0.5)
    assert bins.observed_rate[9] == pytest.approx(0.5)
    assert np.isnan(bins.mean_predicted[1]) and np.isnan(bins.observed_rate[1])
    np.testing.assert_allclose(bins.edges, np.linspace(0, 1, 11))


def test_bootstrap_of_identical_scores_is_zero() -> None:
    scores_a = float_array([0.1, 0.5, 0.9, 0.3])

    interval = paired_bootstrap(scores_a, scores_a.copy())

    assert (interval.mean, interval.low, interval.high) == (0.0, 0.0, 0.0)


def test_bootstrap_of_constant_difference_is_that_difference() -> None:
    scores_a = float_array([0.2, 0.4, 0.6])

    interval = paired_bootstrap(scores_a - 0.1, scores_a)

    assert interval.mean == pytest.approx(-0.1)
    assert interval.low == pytest.approx(-0.1) and interval.high == pytest.approx(-0.1)


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    rng = np.random.default_rng(1)
    scores_a, scores_b = rng.random(200), rng.random(200)

    first, second = (
        paired_bootstrap(scores_a, scores_b, seed=3),
        paired_bootstrap(scores_a, scores_b, seed=3),
    )

    assert first == second
    assert first.low < first.mean < first.high


def test_bootstrap_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="equal"):
        paired_bootstrap(float_array([0.1, 0.2]), float_array([0.1]))


def test_match_draws_draw_as_many_matches_as_there_are() -> None:
    draws = match_draws(5, n_resamples=200, seed=1)

    assert draws.shape == (200, 5)
    assert (draws.sum(axis=1) == 5).all()
    assert (draws >= 0).all()


def test_match_totals_sum_each_matchs_values() -> None:
    sums, counts = match_totals(np.array([1.0, 2.0, 4.0]), ["b", "a", "b"], ["a", "b"])

    np.testing.assert_array_equal(sums, [2.0, 5.0])
    np.testing.assert_array_equal(counts, [1.0, 2.0])


def test_a_match_bootstrap_is_wider_than_a_forecast_one_when_matches_differ() -> None:
    rng = np.random.default_rng(0)
    matches = [f"m{index // 50}" for index in range(500)]
    match_effect = np.repeat(rng.normal(scale=0.2, size=10), 50)
    a = 0.4 + match_effect + rng.normal(scale=0.01, size=500)
    b = np.full(500, 0.4)

    by_match = paired_match_bootstrap(a, b, matches, n_resamples=500)
    by_forecast = paired_bootstrap(a, b, n_resamples=500)

    assert by_match.mean == pytest.approx(by_forecast.mean)
    assert by_match.high - by_match.low > 3 * (by_forecast.high - by_forecast.low)
    assert by_match.low <= by_match.mean <= by_match.high


def test_a_match_bootstrap_is_reproducible_and_checks_its_inputs() -> None:
    a, b = np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.2, 0.2, 0.2, 0.2])

    first = paired_match_bootstrap(a, b, ["x", "x", "y", "y"], seed=3)
    second = paired_match_bootstrap(a, b, ["x", "x", "y", "y"], seed=3)

    assert first == second
    with pytest.raises(ValueError, match="equal, non-empty"):
        paired_match_bootstrap(a, b[:2], ["x", "x", "y", "y"])
