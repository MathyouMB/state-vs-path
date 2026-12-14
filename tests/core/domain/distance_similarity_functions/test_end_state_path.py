from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike

from distance_similarity_functions import (
    VELOCITY_LAG_FRAMES,
    BatchDistanceFunction,
    DistanceFunction,
    EndStatePathDistance,
    EndStatePathWeights,
    FlaggedGroupedCostDistance,
    InteractionWeights,
    LowerBoundedDistance,
    mirrored_situation,
)
from distance_similarity_functions.end_state import FEATURE_NAMES as END_STATE_FEATURE_NAMES
from distance_similarity_functions.end_state import end_state_frames, end_state_trajectory
from distance_similarity_functions.end_state_path import (
    FEATURE_NAMES,
    FEATURES,
    GROUPS,
    MIRROR_COLUMNS,
)
from distance_similarity_functions.interaction import INTERACTION_FEATURE_NAMES, InteractionScales
from distance_similarity_functions.multi_agent import FEATURES as SHAPE_FEATURES
from distance_similarity_functions.multi_agent import FeatureWeights
from soccer_situation_domain import Situation, TrackingSequence

N = 20
SITUATION_IDS = ("a", "b", "c", "d")

# Home (in possession, attacking +x): keeper, the carrier half a metre from the ball, and
# teammates 3, 4 and 5 m from the carrier.
HOME = np.array(
    [[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]], dtype=float
)
# Away (defending +x): keeper on the goal line, one defender 5 m from the carrier, the rest
# spread out.
AWAY = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]], float)
BALL = (10.0, 0.0)
FAR_FROM_EVERY_ATTACKER = (30.0, 30.0)


def still(players: np.ndarray, n: int = N) -> np.ndarray:
    return np.repeat(players[None], n, axis=0).copy()


def scene(
    n: int = N, ball: ArrayLike = BALL, home: np.ndarray = HOME, away: np.ndarray = AWAY
) -> TrackingSequence:
    positions = np.asarray(ball, dtype=np.float64)
    return TrackingSequence(
        timestamps=np.arange(n, dtype=np.float64) * 0.04,
        ball=np.repeat(positions[None], n, axis=0) if positions.ndim == 1 else positions.copy(),
        home_players=still(home, n) if home.ndim == 2 else home.copy(),
        away_players=still(away, n) if away.ndim == 2 else away.copy(),
    )


def drifting(seed: int, n: int = N) -> TrackingSequence:
    """A scene whose players and ball move a little every frame."""

    rng = np.random.default_rng(seed)
    home = still(HOME, n) + np.cumsum(rng.normal(0, 0.2, (n, len(HOME), 2)), axis=0)
    away = still(AWAY, n) + np.cumsum(rng.normal(0, 0.2, (n, len(AWAY), 2)), axis=0)
    ball = home[:, 1] + rng.normal(0, 0.3, (n, 2))
    return scene(n, ball=ball, home=home, away=away)


def situation(sid: str, seq: TrackingSequence) -> Situation:
    return Situation(sid, "M", 1, seq)


def distance(**kwargs: Any) -> EndStatePathDistance:
    teams = {("M", sid): "Home" for sid in SITUATION_IDS}
    return EndStatePathDistance(teams, **kwargs)


def rms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_each_frame_has_the_end_state_of_that_frame_alone() -> None:
    tracking = drifting(1)

    frames = end_state_frames(tracking, "Home")

    one_frame_states = end_state_trajectory(tracking, "Home", state_frames=1)
    np.testing.assert_array_equal(
        frames[VELOCITY_LAG_FRAMES:], one_frame_states[VELOCITY_LAG_FRAMES:]
    )


def test_velocities_are_undefined_before_their_lag() -> None:
    frames = end_state_frames(drifting(1), "Home")

    velocities = [
        END_STATE_FEATURE_NAMES.index(name)
        for name in END_STATE_FEATURE_NAMES
        if "velocity" in name
    ]
    assert np.isnan(frames[:VELOCITY_LAG_FRAMES, velocities]).all()
    assert np.isfinite(frames[VELOCITY_LAG_FRAMES:, velocities]).all()


def test_the_groups_cover_every_end_state_feature_but_the_carrier_flag_once() -> None:
    grouped = sorted(column for columns in GROUPS.values() for column in columns)

    assert grouped == list(range(len(FEATURE_NAMES)))
    assert set(FEATURE_NAMES) == set(END_STATE_FEATURE_NAMES) - {"carrier_assigned"}


def test_mirror_columns_are_the_y_features() -> None:
    names = [FEATURE_NAMES[column] for column in MIRROR_COLUMNS]

    assert names == [
        "ball_y",
        "att_centroid_y",
        "def_centroid_y",
        "ball_velocity_y",
        "att_centroid_velocity_y",
        "def_centroid_velocity_y",
    ]


def test_satisfies_the_distance_protocols() -> None:
    fn: DistanceFunction = distance()

    assert isinstance(fn, BatchDistanceFunction)
    assert isinstance(fn, LowerBoundedDistance)
    assert isinstance(fn, FlaggedGroupedCostDistance)


def test_identical_situations_have_zero_distance() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(1))

    value = distance()(a, b)

    assert value == 0.0


def test_distance_is_symmetric() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    fn = distance()

    there, back = fn(a, b), fn(b, a)

    assert there == pytest.approx(back)


def test_one_frame_pair_costs_the_weighted_mean_of_the_group_differences() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    fn = distance(window=0, last_frames=1, mirror_invariant=False)
    a_frame, b_frame = fn.frame_features(a)[0], fn.frame_features(b)[0]

    value = fn(a, b)

    group_costs = [rms(a_frame[columns], b_frame[columns]) for columns in GROUPS.values()]
    assert value == pytest.approx(sum(group_costs) / len(GROUPS))


def test_carrier_groups_drop_out_where_one_frame_has_no_carrier() -> None:
    with_carrier = situation("a", scene())
    without_carrier = situation("b", scene(ball=FAR_FROM_EVERY_ATTACKER))
    fn = distance(
        window=0,
        last_frames=1,
        mirror_invariant=False,
        interaction_weights=InteractionWeights(carrier_status=1.0),
    )
    a_frame, b_frame = fn.frame_features(with_carrier)[0], fn.frame_features(without_carrier)[0]

    value = fn(with_carrier, without_carrier)

    defined = [group for group in GROUPS if group not in ("pressure", "support", "closing_speed")]
    group_costs = [rms(a_frame[GROUPS[group]], b_frame[GROUPS[group]]) for group in defined]
    carrier_mismatch = 1.0
    assert value == pytest.approx((sum(group_costs) + carrier_mismatch) / (len(defined) + 1))


def test_the_carrier_flag_has_no_weight_by_default() -> None:
    fn = distance()

    weight = fn.flag_weight

    assert weight == 0.0


def test_shared_features_are_scaled_as_in_multi_agent_and_interaction() -> None:
    scales = {name: scale for name, (scale, _) in FEATURES.items()}

    shape_scales = {name: scale for name, (scale, _) in SHAPE_FEATURES.items()}
    interaction_scales = dict(
        zip(INTERACTION_FEATURE_NAMES, InteractionScales().as_array(), strict=True)
    )
    assert shape_scales | interaction_scales == {
        name: scales[name] for name in shape_scales | interaction_scales
    }


def test_shared_groups_take_the_multi_agent_and_interaction_weights() -> None:
    fn = distance(
        shape_weights=FeatureWeights(centroids=2.0),
        interaction_weights=InteractionWeights(support=3.0),
        end_state_weights=EndStatePathWeights(goal_side=4.0),
    )

    weights = fn.group_weights()

    assert (weights["centroids"], weights["support"], weights["goal_side"]) == (2.0, 3.0, 4.0)


def test_more_pressure_on_the_carrier_moves_a_situation_further_away() -> None:
    pressed = AWAY.copy()
    pressed[1] = [11.5, 1.0]
    base, same_scene, pressed_scene = (
        situation("a", scene()),
        situation("b", scene()),
        situation("c", scene(away=pressed)),
    )
    fn = distance()

    same, different = fn(base, same_scene), fn(base, pressed_scene)

    assert same == 0.0
    assert different > 0.0


def test_a_mirrored_copy_is_at_distance_zero_only_when_invariant() -> None:
    a = situation("a", drifting(4))
    b = replace(mirrored_situation(a), id="b")

    invariant, plain = distance()(a, b), distance(mirror_invariant=False)(a, b)

    assert invariant == pytest.approx(0.0, abs=1e-12)
    assert plain > 0.0


def test_player_order_does_not_change_the_distance() -> None:
    a = situation("a", drifting(5))
    shuffled = TrackingSequence(
        a.tracking.timestamps,
        a.tracking.ball,
        a.tracking.home_players[:, ::-1],
        a.tracking.away_players[:, [3, 0, 6, 1, 5, 2, 4]],
    )

    value = distance()(a, situation("b", shuffled))

    assert value == pytest.approx(0.0, abs=1e-12)


def test_distances_to_scores_each_candidate_as_on_its_own() -> None:
    query = situation("a", drifting(1))
    candidates = [situation(sid, drifting(seed)) for seed, sid in enumerate(("b", "c", "d"), 2)]
    fn = distance()

    distances = fn.distances_to(query, candidates)

    np.testing.assert_array_equal(distances, [fn(query, c) for c in candidates])


def test_lower_bounds_never_exceed_the_distances() -> None:
    query = situation("a", drifting(1))
    candidates = [
        situation("b", drifting(2)),
        situation("c", scene()),
        situation("d", scene(ball=FAR_FROM_EVERY_ATTACKER)),
    ]
    fn = distance()

    bounds = fn.lower_bounds_to(query, candidates)

    assert (bounds <= fn.distances_to(query, candidates)).all()


def test_situations_of_different_lengths_are_rejected() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2, n=N + 1))

    with pytest.raises(ValueError, match="equal length"):
        distance()(a, b)


def test_cache_computes_each_situation_once_and_changes_no_distance() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    cached, uncached = distance(cache=True), distance()

    first, second = cached.representation(a), cached.representation(a)

    assert first is second
    assert uncached.representation(a) is not uncached.representation(a)
    assert cached(a, b) == uncached(a, b)


def test_last_frames_compares_only_the_end() -> None:
    a = situation("a", drifting(1))

    features = distance(last_frames=3).frame_features(a)

    np.testing.assert_array_equal(features, distance().frame_features(a)[-3:])


def test_negative_weights_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite and >= 0"):
        EndStatePathWeights(goal_side=-1.0)


def test_a_zero_weight_group_has_no_cost_term() -> None:
    fn = distance(end_state_weights=EndStatePathWeights(goal_side=0.0))

    terms = fn.cost_terms(len(FEATURE_NAMES))

    assert len(terms) == len(GROUPS) - 1


def test_a_situation_without_a_possessing_team_is_an_error() -> None:
    with pytest.raises(KeyError, match="no possessing team"):
        distance().distances_to(situation("unknown", scene()), [])
