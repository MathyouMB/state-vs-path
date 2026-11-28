import numpy as np
import pytest

from evaluation.forecasting.prediction import base_rate, precedent_distribution


def labels(values: list[int]) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def test_base_rate_is_add_one_smoothed() -> None:
    rate = base_rate(labels([0, 0, 0, 1]), 3)

    np.testing.assert_allclose(rate, [4 / 7, 2 / 7, 1 / 7])


def test_base_rate_with_no_training_labels_is_uniform() -> None:
    rate = base_rate(labels([]), 4)

    np.testing.assert_allclose(rate, [0.25] * 4)


def test_base_rate_rejects_bad_labels() -> None:
    with pytest.raises(ValueError, match="labels must lie"):
        base_rate(labels([0, 3]), 3)


def test_precedents_without_prior_are_raw_frequencies() -> None:
    forecast = precedent_distribution(labels([0, 0, 1, 1]), np.array([0.9, 0.1]), prior_strength=0)

    np.testing.assert_allclose(forecast, [0.5, 0.5])


def test_prior_strength_shrinks_toward_the_prior() -> None:
    prior = np.array([0.8, 0.2])

    forecast = precedent_distribution(labels([1, 1, 1]), prior, prior_strength=1)
    weak, strong = (
        precedent_distribution(labels([1, 1, 1]), prior, prior_strength=s) for s in (1, 100)
    )

    np.testing.assert_allclose(forecast, [0.8 / 4, (3 + 0.2) / 4])
    assert abs(strong - prior).sum() < abs(weak - prior).sum()


def test_unseen_class_keeps_positive_probability() -> None:
    forecast = precedent_distribution(labels([0, 0]), np.array([0.5, 0.25, 0.25]))

    assert (forecast > 0).all() and forecast.sum() == pytest.approx(1)


def test_precedent_distribution_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        precedent_distribution(labels([0]), np.array([1.0, 0.0]))

    with pytest.raises(ValueError, match="prior_strength"):
        precedent_distribution(labels([0]), np.array([0.5, 0.5]), prior_strength=-1)

    with pytest.raises(ValueError, match="undefined"):
        precedent_distribution(labels([]), np.array([0.5, 0.5]), prior_strength=0)
