from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pytest

from distance_similarity_functions import BallDTWDistance, DistanceFunction
from evaluation import per_fold_rankings
from evaluation.protocol import base_rate_forecasts, cross_match_rankings, precedent_forecasts
from nearest_neighbor_retrieval_algorithms import BruteForceRetriever
from situation_corpus import Target, base_rate
from soccer_situation_domain import Situation, SituationKey, TrackingSequence, situation_key


def situation(match: str, sid: str, x: float) -> Situation:
    """A one-frame situation whose only feature is the ball's x position."""
    seq = TrackingSequence(
        timestamps=np.zeros(1),
        ball=np.array([[x, 0.0]]),
        home_players=np.zeros((1, 1, 2)),
        away_players=np.zeros((1, 1, 2)),
    )
    return Situation(id=sid, match_id=match, period=1, tracking=seq)


def ball_x_distance(a: Situation, b: Situation) -> float:
    return abs(float(a.tracking.ball[0, 0]) - float(b.tracking.ball[0, 0]))


SITUATIONS = [
    situation("A", "a1", 0.0),
    situation("A", "a2", 1.0),
    situation("B", "b1", 0.5),
    situation("B", "b2", 10.0),
    situation("C", "c1", 2.0),
    situation("C", "c2", 0.1),
]


def rankings(max_neighbours: int = 10) -> dict[SituationKey, tuple[SituationKey, ...]]:
    return cross_match_rankings(SITUATIONS, ball_x_distance, BruteForceRetriever(), max_neighbours)


def test_rankings_exclude_the_query_match_and_are_nearest_first() -> None:
    ranked = rankings()

    assert ranked[("A", "a1")] == (("C", "c2"), ("B", "b1"), ("C", "c1"), ("B", "b2"))
    for (match, _), neighbours in ranked.items():
        assert all(n_match != match for n_match, _ in neighbours)


def test_rankings_are_truncated_to_max_neighbours() -> None:
    ranked = rankings(max_neighbours=2)

    assert all(len(v) == 2 for v in ranked.values())


def test_rankings_report_progress() -> None:
    calls: list[tuple[int, int]] = []

    cross_match_rankings(
        SITUATIONS,
        ball_x_distance,
        BruteForceRetriever(),
        3,
        progress=lambda d, n: calls.append((d, n)),
    )

    assert calls[-1] == (6, 6) and len(calls) == 6


def test_a_single_match_cannot_be_evaluated() -> None:
    with pytest.raises(ValueError, match=">= 2 matches"):
        cross_match_rankings(SITUATIONS[:2], ball_x_distance, BruteForceRetriever(), 3)


def target(labels: Mapping[str, int | None]) -> Target:
    by_key = {situation_key(s): labels[s.id] for s in SITUATIONS}
    return Target(name="t", classes=("no", "yes"), labels=by_key)


def test_base_rate_uses_only_other_matches() -> None:
    t = target({"a1": 1, "a2": 1, "b1": 0, "b2": 0, "c1": 0, "c2": 1})

    forecasts = base_rate_forecasts(t, [situation_key(s) for s in SITUATIONS])
    row = forecasts.keys.index(("A", "a1"))

    # other matches: B (0, 0) and C (0, 1) -> counts (3, 1), add-one -> (4, 2) / 6
    np.testing.assert_allclose(forecasts.probs[row], [4 / 6, 2 / 6])


def test_precedent_forecast_counts_the_k_nearest_neighbours() -> None:
    t = target({"a1": 1, "a2": 1, "b1": 0, "b2": 1, "c1": 1, "c2": 1})

    forecasts = precedent_forecasts(t, rankings(), k=2, prior_strength=0)
    row = forecasts.keys.index(("A", "a1"))

    np.testing.assert_allclose(forecasts.probs[row], [0.5, 0.5])  # c2 = yes, b1 = no
    assert forecasts.y[row] == 1


def test_prior_comes_from_other_matches() -> None:
    t = target({"a1": 0, "a2": 0, "b1": 1, "b2": 1, "c1": 1, "c2": 1})
    prior = base_rate(np.array([1, 1, 1, 1]), 2)

    forecasts = precedent_forecasts(t, rankings(), k=1, prior_strength=1)
    row = forecasts.keys.index(("A", "a1"))

    np.testing.assert_allclose(forecasts.probs[row], (np.array([0, 1]) + prior) / 2)


def test_unlabelled_queries_and_neighbours_are_skipped() -> None:
    t = target({"a1": 1, "a2": None, "b1": None, "b2": 0, "c1": 1, "c2": 0})

    forecasts = precedent_forecasts(t, rankings(), k=2, prior_strength=0)
    base_rates = base_rate_forecasts(t, list(rankings()))
    row = forecasts.keys.index(("A", "a1"))

    assert ("A", "a2") not in forecasts.keys and ("B", "b1") not in forecasts.keys
    np.testing.assert_allclose(forecasts.probs[row], [0.5, 0.5])  # c2 = no, (b1 skipped), c1 = yes
    assert set(base_rates.keys) == set(forecasts.keys)


def test_too_few_labelled_precedents_raises() -> None:
    t = target({"a1": 1, "a2": 1, "b1": 0, "b2": 0, "c1": 0, "c2": 1})

    with pytest.raises(ValueError, match="rank more neighbours"):
        precedent_forecasts(t, rankings(max_neighbours=2), k=3)


def test_own_match_labels_never_change_its_forecasts() -> None:
    base = {"a1": 1, "a2": 0, "b1": 0, "b2": 1, "c1": 1, "c2": 0}
    flipped = {**base, "a2": 1}  # change only another situation in match A

    for make in (
        lambda t: precedent_forecasts(t, rankings(), k=3),
        lambda t: base_rate_forecasts(t, list(rankings())),
    ):
        before, after = make(target(base)), make(target(flipped))
        row_b, row_a = before.keys.index(("A", "a1")), after.keys.index(("A", "a1"))

        np.testing.assert_array_equal(before.probs[row_b], after.probs[row_a])


def test_per_fold_rankings_fit_without_the_held_out_match_and_match_fixed_rankings() -> None:
    fitted_on: list[set[str]] = []

    def fit(training: Sequence[Situation]) -> DistanceFunction:
        fitted_on.append({s.match_id for s in training})
        return ball_x_distance

    ranked = per_fold_rankings(SITUATIONS, fit, BruteForceRetriever(), 10)

    assert fitted_on == [{"B", "C"}, {"A", "C"}, {"A", "B"}]  # once per held-out match
    assert ranked == rankings()
    assert list(ranked) == [situation_key(s) for s in SITUATIONS]


@dataclass(frozen=True)
class FittedBallX:
    """``ball_x_distance``, saying how many training situations it was fitted on."""

    fitted_on: int

    def __call__(self, a: Situation, b: Situation) -> float:
        return ball_x_distance(a, b)

    def fitted_parameters(self) -> dict[str, float]:
        return {"training_situations": float(self.fitted_on)}


def fit_ball_x(training: Sequence[Situation]) -> FittedBallX:
    return FittedBallX(len(training))


def test_per_fold_rankings_tell_what_each_fold_fitted() -> None:
    told: dict[str, dict[str, float]] = {}

    ranked = per_fold_rankings(
        SITUATIONS, fit_ball_x, BruteForceRetriever(), 10, on_fold=told.__setitem__
    )

    assert ranked == rankings()
    assert told == {match: {"training_situations": 4.0} for match in ("A", "B", "C")}


def test_a_fold_whose_distance_says_nothing_tells_nothing() -> None:
    told: list[dict[str, float]] = []

    per_fold_rankings(
        SITUATIONS,
        lambda _: ball_x_distance,
        BruteForceRetriever(),
        3,
        on_fold=lambda _, fitted: told.append(fitted),
    )

    assert told == [{}, {}, {}]


def test_per_fold_rankings_report_progress() -> None:
    calls: list[tuple[int, int]] = []

    per_fold_rankings(
        SITUATIONS,
        lambda _: ball_x_distance,
        BruteForceRetriever(),
        3,
        progress=lambda d, n: calls.append((d, n)),
    )

    assert calls == [(2, 6), (4, 6), (6, 6)]  # once per fold


def test_per_fold_rankings_need_two_matches_and_a_worker() -> None:
    with pytest.raises(ValueError, match=">= 2 matches"):
        per_fold_rankings(SITUATIONS[:2], lambda _: ball_x_distance, BruteForceRetriever(), 3)

    with pytest.raises(ValueError, match="workers"):
        per_fold_rankings(
            SITUATIONS, lambda _: ball_x_distance, BruteForceRetriever(), 3, workers=0
        )


def test_parallel_rankings_equal_serial_rankings() -> None:
    # A distance from src/ (picklable by reference); on one-frame situations ball DTW is the
    # Euclidean ball distance, so the expected order is the same as ball_x_distance's.
    serial = cross_match_rankings(SITUATIONS, BallDTWDistance(), BruteForceRetriever(), 3)
    parallel = cross_match_rankings(
        SITUATIONS, BallDTWDistance(), BruteForceRetriever(), 3, workers=2
    )

    assert parallel == serial
    assert list(parallel) == list(serial)  # same query order too


def test_parallel_rankings_report_progress_to_the_end() -> None:
    calls: list[tuple[int, int]] = []

    cross_match_rankings(
        SITUATIONS,
        BallDTWDistance(),
        BruteForceRetriever(),
        3,
        progress=lambda d, n: calls.append((d, n)),
        workers=2,
    )

    assert calls[-1] == (6, 6)


def test_workers_must_be_positive() -> None:
    with pytest.raises(ValueError, match="workers"):
        cross_match_rankings(SITUATIONS, ball_x_distance, BruteForceRetriever(), 3, workers=0)
