import numpy as np
import pytest

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import GroupedCostDistance, LowerBoundedDistance
from distance_similarity_functions.dtw.banded import CostTerm, grouped_cost_dtw
from distance_similarity_functions.dtw.lower_bounds import (
    SAFETY_FACTOR,
    blocked,
    box_lower_bounds,
    grouped_cost_lower_bounds,
    query_envelope,
)
from distance_similarity_functions.dtw.threads import max_threads
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import FeatureWeights, MultiAgentDistance
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

TERMS = [CostTerm((0, 1, 2), 0.5), CostTerm((3, 4), 2.0, "norm"), CostTerm((5,), 1.0)]


def test_envelope_is_the_min_and_max_over_the_window() -> None:
    query = np.array([[0.0, 5.0], [3.0, 1.0], [-1.0, 2.0], [4.0, 0.0]])

    lower, upper = query_envelope(query, 1)
    lower0, upper0 = query_envelope(query, 0)

    np.testing.assert_array_equal(lower, [[0, 1], [-1, 1], [-1, 0], [-1, 0]])
    np.testing.assert_array_equal(upper, [[3, 5], [3, 5], [4, 2], [4, 2]])
    np.testing.assert_array_equal(lower0, query)
    np.testing.assert_array_equal(upper0, query)


@pytest.mark.parametrize("window", [0, 1, 3, 30])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_bound_never_exceeds_the_distance(window: int, scale: float) -> None:
    rng = np.random.default_rng(window)
    n, features, batch = 20, 6, 200
    query = rng.normal(scale=scale, size=(n, features))
    # Candidates from near-copies of the query (tight bounds) to unrelated series.
    noise = rng.normal(size=(n, features, batch)) * np.geomspace(1e-6, 1.0, batch) * scale
    candidates = query[:, :, None] + noise
    candidates[..., -50:] = rng.normal(scale=scale, size=(n, features, 50))

    bounds = grouped_cost_lower_bounds(query, candidates, TERMS, window)
    exact = grouped_cost_dtw(query, candidates, TERMS, window)

    assert (bounds <= exact).all()
    assert (bounds >= 0).all()
    assert (bounds[-50:] < exact[-50:]).all()  # far candidates: a real gap, not equality


def test_bound_is_zero_for_a_copy_of_the_query_and_positive_when_out_of_envelope() -> None:
    query = np.arange(12.0).reshape(6, 2)
    candidates = np.stack([query, query + 100.0], axis=-1)

    bounds = grouped_cost_lower_bounds(query, candidates, [CostTerm((0, 1), 1.0)], 0)
    wide = grouped_cost_lower_bounds(query, candidates, [CostTerm((0, 1), 1.0)], 1)

    assert bounds[0] == 0.0
    assert bounds[1] == pytest.approx(100.0 * SAFETY_FACTOR, rel=1e-12)
    # A wider window widens the envelope: frames step 2 apart, so the gap shrinks to 98
    # in every frame but the last.
    assert wide[1] == pytest.approx((5 * 98 + 100) / 6 * SAFETY_FACTOR, rel=1e-12)


def test_bound_with_a_precomputed_envelope_is_the_same() -> None:
    rng = np.random.default_rng(1)
    query, candidates = rng.normal(size=(9, 6)), rng.normal(size=(9, 6, 5))
    envelope = query_envelope(query, 2)

    precomputed = grouped_cost_lower_bounds(query, candidates, TERMS, 2, envelope)
    computed = grouped_cost_lower_bounds(query, candidates, TERMS, 2)

    np.testing.assert_array_equal(precomputed, computed)


def test_an_envelope_of_another_query_is_rejected() -> None:
    rng = np.random.default_rng(1)
    query, candidates = rng.normal(size=(9, 6)), rng.normal(size=(9, 6, 5))

    with pytest.raises(ValueError, match="envelope"):
        grouped_cost_lower_bounds(query, candidates, TERMS, 2, query_envelope(query[:4], 2))


def test_a_candidate_with_nan_features_is_never_pruned() -> None:
    query = np.zeros((5, 2))
    candidates = np.zeros((5, 2, 2))
    candidates[2, 1, 1] = np.nan

    bounds = grouped_cost_lower_bounds(query, candidates, [CostTerm((0, 1), 1.0)], 1)

    assert bounds[0] == 0.0
    assert bounds[1] == -np.inf


def test_bounds_reject_what_they_cannot_bound_and_bad_inputs() -> None:
    query, candidates = np.zeros((5, 2)), np.zeros((5, 2, 3))

    with pytest.raises(ValueError, match="rms_if_defined"):
        grouped_cost_lower_bounds(query, candidates, [CostTerm((0,), 1.0, "rms_if_defined")], 1)

    with pytest.raises(ValueError, match="candidates"):
        grouped_cost_lower_bounds(query, np.zeros((3, 5, 2)), [CostTerm((0,), 1.0)], 1)

    with pytest.raises(ValueError, match="at least one cost term"):
        grouped_cost_lower_bounds(query, candidates, [], 1)

    with pytest.raises(ValueError, match="columns must lie"):
        grouped_cost_lower_bounds(query, candidates, [CostTerm((2,), 1.0)], 1)

    with pytest.raises(ValueError, match="window"):
        query_envelope(query, -1)


# --- the distances' lower_bounds_to ---------------------------------------------------------


def ball_situation(sid: str, ball: np.ndarray) -> Situation:
    n = len(ball)
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=ball,
        home_players=np.zeros((n, 1, 2)),
        away_players=np.zeros((n, 1, 2)),
    )
    return Situation(sid, "M", 1, tracking)


def players(rng: np.random.Generator, keeper_x: float, n: int) -> np.ndarray:
    outfield = rng.uniform(-25, 25, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (n, 10, 2)), axis=0)
    return np.concatenate([np.tile([keeper_x, 0.0], (n, 1, 1)), outfield], axis=1)


def team_situation(sid: str, seed: int, n: int = 25) -> Situation:
    rng = np.random.default_rng(seed)
    tracking = TrackingSequence(
        timestamps=np.asarray(np.arange(n) * 0.04, dtype=np.float64),
        ball=np.cumsum(rng.normal(0, 1.0, (n, 2)), axis=0),
        home_players=players(rng, -48.0, n),
        away_players=players(rng, 48.0, n),
    )
    return Situation(sid, "M", 1, tracking)


def test_ball_lower_bounds_to_never_exceed_distances_to() -> None:
    rng = np.random.default_rng(0)
    query = ball_situation("q", np.cumsum(rng.normal(0, 1, (30, 2)), axis=0))
    candidates = [
        ball_situation(f"c{i}", np.cumsum(rng.normal(0, 1, (30, 2)), axis=0)) for i in range(300)
    ]

    for fn in (BallDTWDistance(), BallDTWDistance(window=0), BallDTWDistance(window=4)):
        bounds, exact = fn.lower_bounds_to(query, candidates), fn.distances_to(query, candidates)
        empty = fn.lower_bounds_to(query, [])

        assert isinstance(fn, LowerBoundedDistance)
        assert bounds.shape == (300,)
        assert (bounds <= exact).all()
        assert empty.shape == (0,)


def test_multi_agent_lower_bounds_to_never_exceed_distances_to() -> None:
    sids = [f"s{i}" for i in range(40)]
    situations = [team_situation(sid, seed) for seed, sid in enumerate(sids)]
    teams = {("M", sid): "Home" for sid in sids}
    query, candidates = situations[0], situations[1:]

    for fn in (
        MultiAgentDistance(teams),
        MultiAgentDistance(teams, window=1),
        MultiAgentDistance(teams, weights=FeatureWeights(ball=0.0, extent=3.0)),
    ):
        bounds, exact = fn.lower_bounds_to(query, candidates), fn.distances_to(query, candidates)
        empty = fn.lower_bounds_to(query, [])

        assert isinstance(fn, LowerBoundedDistance)
        assert (bounds <= exact).all()
        assert (bounds > 0).any()
        assert empty.shape == (0,)


def test_the_interaction_distance_has_a_bound() -> None:
    # It has one since weighted_mean_bounds; tested in test_weighted_mean_bounds.py.
    distance = InteractionAwareDistance({})

    assert isinstance(distance, LowerBoundedDistance)


def test_frame_features_and_cost_terms_reproduce_the_distance() -> None:
    sids = [f"s{i}" for i in range(6)]
    situations = [team_situation(sid, seed) for seed, sid in enumerate(sids)]
    teams = {("M", sid): "Home" for sid in sids}
    a, b = situations[0], situations[1]

    for fn in (
        BallDTWDistance(window=3, mirror_invariant=False),
        MultiAgentDistance(teams, window=2, mirror_invariant=False),
    ):
        assert isinstance(fn, GroupedCostDistance)
        fa, fb = fn.frame_features(a), fn.frame_features(b)

        via_terms = grouped_cost_dtw(fa, fb[..., None], fn.cost_terms(fa.shape[1]), fn.window)

        assert via_terms[0] == fn(a, b)


def test_multi_agent_cost_terms_need_its_feature_columns() -> None:
    teams = {("M", "s0"): "Home"}

    with pytest.raises(ValueError, match="feature columns"):
        MultiAgentDistance(teams).cost_terms(3)


@pytest.mark.parametrize("batch", [0, 1, 5, 63, 1000])
@pytest.mark.parametrize("threads", [2, 3, 8])
def test_threads_give_identical_bounds(batch: int, threads: int) -> None:
    if threads > max_threads():
        pytest.skip(f"this machine has only {max_threads()} threads")
    rng = np.random.default_rng(batch)
    query = rng.normal(size=(15, 6))
    candidates = rng.normal(size=(15, 6, batch))
    if batch > 3:
        candidates[4, 2, 3] = np.nan

    one = grouped_cost_lower_bounds(query, candidates, TERMS, 3, threads=1)
    many = grouped_cost_lower_bounds(query, candidates, TERMS, 3, threads=threads)

    np.testing.assert_array_equal(one, many)
    if batch > 3:
        assert many[3] == -np.inf


@pytest.mark.parametrize("threads", [0, -1, True, max_threads() + 1])
def test_bad_thread_counts_are_rejected(threads: int) -> None:
    query, candidates = np.zeros((5, 2)), np.zeros((5, 2, 3))
    terms = [CostTerm((0,), 1.0)]

    with pytest.raises(ValueError, match="threads"):
        grouped_cost_lower_bounds(query, candidates, terms, 1, threads=threads)


def test_a_box_of_one_candidate_has_that_candidates_bound_exactly() -> None:
    rng = np.random.default_rng(7)
    query = rng.normal(size=(20, 6))
    candidates = rng.normal(size=(20, 6, 50))
    candidates[3, 2, 9] = np.nan
    envelope = query_envelope(query, 3)
    blocks = blocked(candidates, 8)

    boxed = box_lower_bounds(
        [envelope], blocks, blocks, TERMS, np.arange(7), np.array([8, 8, 8, 8, 8, 8, 2])
    )

    np.testing.assert_array_equal(boxed, grouped_cost_lower_bounds(query, candidates, TERMS, 3))
    assert boxed[9] == -np.inf


def test_blocks_hold_consecutive_candidates() -> None:
    values = np.arange(2 * 3 * 7, dtype=np.float64).reshape(2, 3, 7)

    blocks = blocked(values, 3)

    assert blocks.shape == (3, 2, 3, 3)
    np.testing.assert_array_equal(blocks[1], values[:, :, 3:6])
    np.testing.assert_array_equal(blocks[2, :, :, :1], values[:, :, 6:])


@pytest.mark.parametrize("threads", [1, 2])
def test_a_box_bound_is_at_most_the_bound_of_everything_in_it(threads: int) -> None:
    rng = np.random.default_rng(8)
    query = rng.normal(size=(20, 6))
    spread = np.geomspace(1e-3, 3, 600)
    candidates = query[:, :, None] + rng.normal(size=(20, 6, 600)) * spread
    envelope = query_envelope(query, 2)
    starts = np.arange(0, 600, 2)
    lower = blocked(np.minimum.reduceat(candidates, starts, axis=2), 100)
    upper = blocked(np.maximum.reduceat(candidates, starts, axis=2), 100)

    boxed = box_lower_bounds([envelope], lower, upper, TERMS, np.array([0, 2]), np.array([100, 50]))
    far = box_lower_bounds(
        [envelope], lower + 10, upper + 10, TERMS, np.array([1]), np.array([1]), threads
    )

    each = grouped_cost_lower_bounds(query, candidates, TERMS, 2).reshape(300, 2).min(axis=1)
    assert boxed.shape == (150,)
    assert np.all(boxed <= np.concatenate([each[:100], each[200:250]]))
    assert far[0] > 1


def test_box_bounds_on_several_threads_are_identical() -> None:
    rng = np.random.default_rng(9)
    query = rng.normal(size=(20, 6))
    blocks = blocked(rng.normal(size=(20, 6, 1000)), 10)
    every = np.arange(100)
    full = np.full(100, 10)
    envelopes = [query_envelope(query, 2), query_envelope(-query, 2)]

    serial = box_lower_bounds(envelopes, blocks, blocks, TERMS, every, full)
    parallel = box_lower_bounds(envelopes, blocks, blocks, TERMS, every, full, threads=2)

    np.testing.assert_array_equal(serial, parallel)


def test_box_bounds_reject_bad_input() -> None:
    envelope = query_envelope(np.zeros((5, 6)), 1)
    boxes = np.zeros((2, 5, 6, 3))
    one, three = np.array([0]), np.array([3])
    undefined = [CostTerm((0,), 1.0, "rms_if_defined")]

    with pytest.raises(ValueError, match="boxes"):
        box_lower_bounds([envelope], boxes, np.zeros((2, 5, 6, 2)), TERMS, one, three)
    with pytest.raises(ValueError, match="one shape"):
        box_lower_bounds([envelope], boxes, boxes, TERMS, one, np.array([1, 2]))
    with pytest.raises(ValueError, match="sizes"):
        box_lower_bounds([envelope], boxes, boxes, TERMS, one, np.array([4]))
    with pytest.raises(ValueError, match="rms or norm"):
        box_lower_bounds([envelope], boxes, boxes, undefined, one, three)
