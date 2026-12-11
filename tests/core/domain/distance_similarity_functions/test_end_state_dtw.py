from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from distance_similarity_functions import (
    CORPUS_SCALING,
    MIN_FRAMES,
    BatchDistanceFunction,
    EndStateDistance,
    EndStateDTWDistance,
    EndStateHybridDistance,
    EndStateScaling,
    GroupedCostDistance,
    HybridWeighting,
    LowerBoundedDistance,
    grouped_cost_dtw,
    mirrored_situation,
    raw_state_sequences,
)
from distance_similarity_functions.end_state import (
    FEATURE_NAMES,
    end_state_features,
    end_state_trajectory,
    normalize_state,
)
from distance_similarity_functions.end_state_dtw import FIRST_STATE_ROW, raw_state_sequence
from soccer_situation_domain import Situation, TrackingSequence

N = 24
SITUATION_IDS = ("a", "b", "c", "d", "e")

HOME = np.array(
    [[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]], dtype=float
)
AWAY = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]], float)


def drifting(seed: int, n: int = N) -> TrackingSequence:
    """A scene whose players and ball move a little every frame."""

    rng = np.random.default_rng(seed)
    home = HOME[None] + np.cumsum(rng.normal(0, 0.3, (n, len(HOME), 2)), axis=0)
    away = AWAY[None] + np.cumsum(rng.normal(0, 0.3, (n, len(AWAY), 2)), axis=0)
    ball = home[:, 1] + rng.normal(0, 0.3, (n, 2))
    return TrackingSequence(np.arange(n) * 0.04, ball, home, away)


def situation(sid: str, seed: int, n: int = N) -> Situation:
    return Situation(sid, "M", 1, drifting(seed, n))


TEAMS = {("M", sid): "Home" for sid in SITUATION_IDS}


def dtw(**kwargs: Any) -> EndStateDTWDistance:
    return EndStateDTWDistance(TEAMS, **kwargs)


def hybrid(end_state_weight: float, **kwargs: Any) -> EndStateHybridDistance:
    return EndStateHybridDistance(dtw(**kwargs), HybridWeighting(end_state_weight, 0.5, 2.0))


def test_the_sequence_is_the_trajectory_from_its_first_end_state() -> None:
    a = situation("a", 1)

    sequence = raw_state_sequence(a, "Home")

    trajectory = end_state_trajectory(a.tracking, "Home")
    assert FIRST_STATE_ROW == MIN_FRAMES - 1
    assert sequence.shape == (N - FIRST_STATE_ROW, len(FEATURE_NAMES))
    np.testing.assert_array_equal(sequence, trajectory[FIRST_STATE_ROW:])
    np.testing.assert_array_equal(sequence[-1], end_state_features(a.tracking, "Home"))


def test_frame_features_are_the_scaled_sequence() -> None:
    a = situation("a", 1)
    scaling = EndStateScaling(
        tuple(np.full(len(FEATURE_NAMES), 3.0)), CORPUS_SCALING.undefined_values
    )

    features = dtw(scaling=scaling).frame_features(a)

    np.testing.assert_array_equal(features, normalize_state(raw_state_sequence(a, "Home"), scaling))


def test_satisfies_the_distance_protocols() -> None:
    fn = dtw()

    assert isinstance(fn, GroupedCostDistance)
    assert isinstance(fn, LowerBoundedDistance)
    assert isinstance(hybrid(0.5), LowerBoundedDistance)
    assert isinstance(hybrid(0.5), BatchDistanceFunction)


def test_is_dtw_over_the_euclidean_distance_between_states() -> None:
    a, b = situation("a", 1), situation("b", 2)
    fn = dtw(mirror_invariant=False)

    value = fn(a, b)

    expected = grouped_cost_dtw(
        fn.frame_features(a),
        fn.frame_features(b)[..., None],
        fn.cost_terms(len(FEATURE_NAMES)),
        fn.window,
    )[0]
    assert value == expected


def test_without_a_band_the_dtw_is_the_mean_distance_between_states_at_the_same_frame() -> None:
    a, b = situation("a", 1), situation("b", 2)
    fn = dtw(mirror_invariant=False, window=0)

    value = fn(a, b)

    states_a, states_b = fn.frame_features(a), fn.frame_features(b)
    assert value == pytest.approx(np.linalg.norm(states_a - states_b, axis=1).mean())


def test_identical_situations_have_zero_distance_and_the_distance_is_symmetric() -> None:
    a, same, b = situation("a", 1), situation("b", 1), situation("c", 2)
    fn = dtw()

    zero, there, back = fn(a, same), fn(a, b), fn(b, a)

    assert zero == 0.0
    assert there == pytest.approx(back)


def test_a_mirrored_copy_is_at_distance_zero_only_when_invariant() -> None:
    a = situation("a", 4)
    b = replace(mirrored_situation(a), id="b")

    invariant, plain = dtw()(a, b), dtw(mirror_invariant=False)(a, b)

    assert invariant == pytest.approx(0.0, abs=1e-12)
    assert plain > 0.1


def test_distances_to_equals_per_pair_exactly_and_bounds_never_exceed_it() -> None:
    query = situation("a", 1)
    candidates = [situation(sid, seed) for seed, sid in enumerate(("b", "c", "d", "e"), 2)]

    for fn in (
        dtw(),
        dtw(mirror_invariant=False),
        hybrid(0.3),
        hybrid(0.3, mirror_invariant=False),
    ):
        expected = [fn(query, candidate) for candidate in candidates]

        distances = fn.distances_to(query, candidates)
        bounds = fn.lower_bounds_to(query, candidates)

        np.testing.assert_array_equal(distances, expected)
        assert (bounds <= distances).all()


def test_precomputed_sequences_are_used_in_place_of_the_tracking() -> None:
    a, b = situation("a", 1), situation("b", 2)
    sequences = raw_state_sequences([b], TEAMS)
    sequences[("M", "a")] = sequences[("M", "b")]

    value = dtw(raw_sequences=sequences)(a, b)

    assert value == 0.0


def test_cache_computes_each_sequence_once() -> None:
    a = situation("a", 1)
    fn = dtw(cache=True)

    first, second = fn.frame_features(a), fn.frame_features(a)

    assert first is second


def test_situations_of_different_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="equal length"):
        dtw()(situation("a", 1), situation("b", 2, n=N + 1))


def test_distances_to_no_candidates_still_checks_the_query() -> None:
    with pytest.raises(KeyError, match="no possessing team"):
        dtw().distances_to(situation("unknown", 1), [])


def test_the_hybrid_adds_the_two_parts_divided_by_their_spreads() -> None:
    a, b = situation("a", 1), situation("b", 2)
    end_state = EndStateDistance(TEAMS, mirror_invariant=False)(a, b)
    over_time = dtw(mirror_invariant=False)(a, b)

    value = hybrid(0.3, mirror_invariant=False)(a, b)

    assert value == pytest.approx(0.3 * end_state / 0.5 + 0.7 * over_time / 2.0)


def test_the_hybrids_end_state_part_equals_the_end_state_distance_exactly() -> None:
    a = situation("a", 1)
    candidates = [situation(sid, seed) for seed, sid in enumerate(("b", "c", "d"), 2)]
    weighting = HybridWeighting(1.0)

    values = EndStateHybridDistance(dtw(), weighting).distances_to(a, candidates)

    np.testing.assert_array_equal(values, EndStateDistance(TEAMS).distances_to(a, candidates))


def test_a_hybrid_of_weight_zero_is_the_dtw() -> None:
    a = situation("a", 1)
    candidates = [situation(sid, seed) for seed, sid in enumerate(("b", "c", "d"), 2)]

    values = EndStateHybridDistance(dtw(), HybridWeighting(0.0)).distances_to(a, candidates)

    np.testing.assert_array_equal(values, dtw().distances_to(a, candidates))


def test_the_hybrid_takes_the_mirror_image_as_a_whole() -> None:
    a = situation("a", 4)
    b = replace(mirrored_situation(a), id="b")

    value = hybrid(0.5)(a, b)

    assert value == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("weight", "end_state_spread", "dtw_spread"),
    [(-0.1, 1.0, 1.0), (1.1, 1.0, 1.0), (0.5, 0.0, 1.0)],
)
def test_a_weighting_needs_a_weight_in_zero_to_one_and_positive_spreads(
    weight: float, end_state_spread: float, dtw_spread: float
) -> None:
    with pytest.raises(ValueError):
        HybridWeighting(weight, end_state_spread, dtw_spread)


def test_the_hybrid_reports_its_weighting_and_scaling() -> None:
    parameters = hybrid(0.25).fitted_parameters()

    assert parameters["end_state_weight"] == 0.25
    assert parameters["end_state_spread"] == 0.5
    assert parameters["dtw_spread"] == 2.0
    assert parameters["scale:ball_x"] == CORPUS_SCALING.scales[0]
