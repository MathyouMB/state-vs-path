from typing import Any

import numpy as np
import pytest

from distance_similarity_functions import (
    NAMED_SPECS,
    DistanceSpec,
    Dtw,
    DtwDistance,
    EndState,
    FlaggedDtwDistance,
    FrameFlag,
    StateDistance,
    WeightedGroup,
    distance_from_spec,
    named_distance,
    spec_with,
)
from distance_similarity_functions.features import (
    BALL_MOTION,
    BALL_POSITION,
    CARRIER_STATUS,
    DEFENSIVE_PRESSURE,
    TEAM_CENTROIDS,
)
from soccer_situation_domain import Situation, TrackingSequence

N = 20
HOME = np.array(
    [[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]], dtype=float
)
AWAY = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]], float)
TEAMS = {("M", sid): "Home" for sid in ("a", "b", "c", "d")}


def drifting(sid: str, seed: int) -> Situation:
    rng = np.random.default_rng(seed)
    home = np.repeat(HOME[None], N, axis=0) + np.cumsum(rng.normal(0, 0.2, (N, 7, 2)), axis=0)
    away = np.repeat(AWAY[None], N, axis=0) + np.cumsum(rng.normal(0, 0.2, (N, 7, 2)), axis=0)
    ball = home[:, 1] + rng.normal(0, 0.3, (N, 2))
    tracking = TrackingSequence(np.arange(N) * 0.04, ball, home, away)
    return Situation(sid, "M", 1, tracking)


def spec(**kwargs: Any) -> DistanceSpec:
    fields: dict[str, Any] = {
        "name": "test",
        "groups": (WeightedGroup(BALL_POSITION), WeightedGroup(TEAM_CENTROIDS)),
    }
    return DistanceSpec(**(fields | kwargs))


def test_a_spec_needs_a_group() -> None:
    with pytest.raises(ValueError, match="at least one feature group"):
        spec(groups=())


def test_a_spec_cannot_scale_a_feature_it_does_not_compare() -> None:
    with pytest.raises(ValueError, match="scales for features it does not compare"):
        spec(scales={"pressure": 5.0})


def test_an_end_state_cannot_compare_a_flag() -> None:
    with pytest.raises(ValueError, match="cannot compare a flag"):
        spec(time=EndState(), flag=FrameFlag(CARRIER_STATUS.features[0], 1.0))


def test_a_distance_needs_players_unless_it_reads_only_the_ball_position() -> None:
    ball_only = spec(groups=(WeightedGroup(BALL_POSITION),))

    with_players = spec()

    assert (ball_only.tracking, with_players.tracking) == ("ball", "ball_and_players")


def test_a_ball_position_distance_with_the_carrier_flag_needs_players() -> None:
    flagged = spec(
        groups=(WeightedGroup(BALL_POSITION),), flag=FrameFlag(CARRIER_STATUS.features[0])
    )

    assert flagged.tracking == "ball_and_players"


def test_a_group_weight_must_be_finite_and_not_negative() -> None:
    with pytest.raises(ValueError, match="weight must be finite"):
        WeightedGroup(BALL_POSITION, -1.0)


def test_the_spec_decides_the_kind_of_distance() -> None:
    plain = distance_from_spec(spec(), TEAMS)
    flagged = distance_from_spec(spec(flag=FrameFlag(CARRIER_STATUS.features[0])), TEAMS)

    state = distance_from_spec(spec(time=EndState()), TEAMS)

    assert type(plain) is DtwDistance and type(flagged) is FlaggedDtwDistance
    assert isinstance(state, StateDistance) and not hasattr(state, "lower_bounds_to")
    assert not hasattr(plain, "frame_features_and_flags")


def test_an_end_state_takes_no_last_frames() -> None:
    with pytest.raises(ValueError, match="takes no last_frames"):
        distance_from_spec(spec(time=EndState()), TEAMS, last_frames=3)


def test_a_distance_that_reads_players_needs_the_possessing_teams() -> None:
    with pytest.raises(ValueError, match="needs the possessing teams"):
        distance_from_spec(spec())


def test_a_ball_only_distance_needs_no_possessing_team() -> None:
    a, b = drifting("x", 1), drifting("y", 2)

    value = distance_from_spec(NAMED_SPECS["ball"])(a, b)

    assert value > 0


def test_cost_terms_drop_weightless_groups_and_mask_sometimes_undefined_ones() -> None:
    groups = (
        WeightedGroup(BALL_POSITION, 2.0),
        WeightedGroup(TEAM_CENTROIDS, 0.0),
        WeightedGroup(BALL_MOTION, 1.0),
    )

    terms = spec(groups=groups).cost_terms

    assert [(term.columns, term.weight, term.kind) for term in terms] == [
        ((0, 1), 2.0, "rms"),
        ((6, 7, 8), 1.0, "rms_if_defined"),
    ]


def test_a_euclidean_frame_cost_is_one_term_over_every_feature() -> None:
    terms = spec(frame_cost="euclidean").cost_terms

    assert [(term.columns, term.kind) for term in terms] == [((0, 1, 2, 3, 4, 5), "norm")]


def test_a_spec_with_the_multi_agent_groups_is_the_multi_agent_distance() -> None:
    query, candidates = drifting("a", 1), [drifting("b", 2), drifting("c", 3)]

    from_spec = distance_from_spec(NAMED_SPECS["multi_agent"], TEAMS).distances_to(
        query, candidates
    )

    expected = named_distance("multi_agent", TEAMS).distances_to(query, candidates)
    np.testing.assert_array_equal(from_spec, expected)


def test_a_new_combination_scores_pair_by_pair_as_in_batches_and_is_bounded() -> None:
    groups = (
        WeightedGroup(BALL_POSITION),
        WeightedGroup(BALL_MOTION, 2.0),
        WeightedGroup(DEFENSIVE_PRESSURE),
    )
    distance = distance_from_spec(spec(groups=groups, time=Dtw(3)), TEAMS)
    assert isinstance(distance, DtwDistance)
    query = drifting("a", 1)
    candidates = [drifting("b", 2), drifting("c", 3)]

    batched = distance.distances_to(query, candidates)
    bounds = distance.lower_bounds_to(query, candidates)

    np.testing.assert_array_equal(batched, [distance(query, c) for c in candidates])
    assert (bounds <= batched).all()


def test_distances_are_equal_when_they_compute_the_same_thing() -> None:
    same = distance_from_spec(NAMED_SPECS["multi_agent"], TEAMS, cache=True)

    other = distance_from_spec(
        spec_with(NAMED_SPECS["multi_agent"], band_frames=3), TEAMS, cache=True
    )

    assert named_distance("multi_agent", TEAMS, cache=True) == same != other
