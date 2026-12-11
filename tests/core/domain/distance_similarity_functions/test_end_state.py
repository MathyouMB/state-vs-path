from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import ArrayLike

from distance_similarity_functions import (
    CORPUS_SCALING,
    MIN_FRAMES,
    STATE_FRAMES,
    BatchDistanceFunction,
    DistanceFunction,
    EndStateDistance,
    EndStateScaling,
    GroupedCostDistance,
    MissingBallObservationError,
    fit_scaling,
    grouped_cost_dtw,
    mirrored_situation,
)
from distance_similarity_functions.end_state import (
    FEATURE_NAMES,
    FEATURE_SCALES,
    FEATURES,
    MIRROR_COLUMNS,
    UNDEFINED_VALUES,
    backward_velocity,
    end_state_features,
    end_state_trajectory,
    fit_scales,
    in_shooting_cone,
    normalize_state,
)
from distance_similarity_functions.multi_agent import MissingPlayerObservationError
from soccer_situation_domain import Situation, TrackingSequence

NAN = float("nan")
N = 20
SITUATION_IDS = ("a", "b", "c", "d")

# Home (in possession, attacking +x): keeper, the carrier half a metre from the ball, and
# teammates 3, 4 and 5 m from the carrier.
HOME = np.array(
    [[-50, 0], [10.5, 0], [13.5, 0], [10.5, 4], [10.5, -5], [-20, 20], [-20, -20]], dtype=float
)
# Away (defending +x): keeper on the goal line, one defender 5 m from the carrier, the rest
# spread out; three of them are beyond the ball.
AWAY = np.array([[52, 0], [13.5, 4], [40, 10], [40, -10], [0, 25], [0, -25], [-10, 0]], float)
BALL = (10.0, 0.0)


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


def drifting(seed: int) -> TrackingSequence:
    """A scene whose players and ball move a little every frame."""

    rng = np.random.default_rng(seed)
    home = still(HOME) + np.cumsum(rng.normal(0, 0.2, (N, len(HOME), 2)), axis=0)
    away = still(AWAY) + np.cumsum(rng.normal(0, 0.2, (N, len(AWAY), 2)), axis=0)
    ball = home[:, 1] + rng.normal(0, 0.3, (N, 2))
    return scene(ball=ball, home=home, away=away)


def situation(sid: str, seq: TrackingSequence) -> Situation:
    return Situation(sid, "M", 1, seq)


def distance(**kwargs: Any) -> EndStateDistance:
    teams = {("M", sid): "Home" for sid in SITUATION_IDS}
    return EndStateDistance(teams, **kwargs)


def feature(features: np.ndarray, name: str) -> float:
    return float(features[FEATURE_NAMES.index(name)])


def test_ball_features_by_hand() -> None:
    seq = scene(ball=np.column_stack([np.arange(N) * 0.2, np.full(N, -4.0)]))  # 5 m/s along +x

    features = end_state_features(seq, "Home")

    last_x = np.arange(N - STATE_FRAMES, N) * 0.2
    assert feature(features, "ball_x") == pytest.approx(last_x.mean())
    assert feature(features, "ball_y") == pytest.approx(-4.0)
    assert feature(features, "ball_velocity_x") == pytest.approx(5.0)
    assert feature(features, "ball_velocity_y") == pytest.approx(0.0)
    assert feature(features, "ball_speed") == pytest.approx(5.0)
    assert feature(features, "touchline_distance") == pytest.approx(34.0 - 4.0)
    assert feature(features, "goal_distance") == pytest.approx(np.hypot(52.5 - last_x, 4.0).mean())
    assert feature(features, "goal_angle") == pytest.approx(np.arctan2(4.0, 52.5 - last_x).mean())


@pytest.mark.parametrize("state_frames", [1, 3, 15])
def test_the_state_averages_the_chosen_number_of_last_frames(state_frames: int) -> None:
    ball_x = np.arange(N) * 0.2
    seq = scene(ball=np.column_stack([ball_x, np.zeros(N)]))

    state = distance(state_frames=state_frames).state(situation("a", seq))

    ball_x_scale = FEATURE_SCALES[FEATURE_NAMES.index("ball_x")]
    assert feature(state, "ball_x") * ball_x_scale == pytest.approx(ball_x[-state_frames:].mean())


def test_a_longer_state_needs_a_longer_situation() -> None:
    with pytest.raises(ValueError, match="at least 21 frames"):
        distance(state_frames=16).state(situation("a", scene()))


def test_a_state_of_no_frames_is_rejected() -> None:
    with pytest.raises(ValueError, match="state_frames must be"):
        distance(state_frames=0)


def test_counts_around_the_ball_by_hand() -> None:
    features = end_state_features(scene(), "Home")

    assert feature(features, "nearest_attacker_distance") == pytest.approx(0.5)
    assert feature(features, "nearest_defender_distance") == pytest.approx(np.hypot(3.5, 4))
    assert feature(features, "defenders_within_5m") == 0
    assert feature(features, "defenders_within_10m") == 1
    assert feature(features, "attackers_within_10m") == 4
    assert feature(features, "defenders_goal_side") == 4
    assert feature(features, "attackers_ahead_of_ball") == 4
    assert feature(features, "defenders_in_shooting_cone") == 1  # the keeper
    assert feature(features, "att_most_advanced_x") == pytest.approx(13.5)


def test_carrier_features_come_from_the_interaction_features() -> None:
    features = end_state_features(scene(), "Home")

    assert feature(features, "carrier_assigned") == 1.0
    assert feature(features, "pressure") == pytest.approx(5.0)
    assert feature(features, "support_nearest") == pytest.approx(3.0)
    assert feature(features, "support_mean3") == pytest.approx(4.0)
    assert feature(features, "closing_speed") == pytest.approx(0.0)


def test_carrier_features_are_undefined_without_a_carrier() -> None:
    features = end_state_features(scene(ball=(30.0, 30.0)), "Home")  # far from everyone

    assert feature(features, "carrier_assigned") == 0.0
    assert np.isnan([feature(features, name) for name in UNDEFINED_VALUES]).all()


def test_only_the_last_frames_count() -> None:
    early = still(HOME)
    early[: N - MIN_FRAMES, 2] = [-40, 30]  # a teammate far away until the last frames
    late = still(HOME)

    features, unchanged = (
        end_state_features(scene(home=early), "Home"),
        end_state_features(scene(home=late), "Home"),
    )

    np.testing.assert_array_equal(features, unchanged)


def test_team_centroid_velocities_follow_the_outfield_players() -> None:
    home = still(HOME) + (np.arange(N) * 0.08)[:, None, None] * np.array([1.0, 0.0])  # 2 m/s
    ball = home[:, 1] - [0.5, 0.0]

    features = end_state_features(scene(ball=ball, home=home), "Home")

    assert feature(features, "att_centroid_velocity_x") == pytest.approx(2.0)
    assert feature(features, "att_centroid_velocity_y") == pytest.approx(0.0)
    assert feature(features, "def_centroid_velocity_x") == pytest.approx(0.0)


def test_backward_velocity_uses_timestamps() -> None:
    positions = np.array([[0.0], [1.0], [3.0], [6.0]])
    times = np.array([0.0, 0.5, 1.0, 2.0])

    velocity = backward_velocity(positions, times, lag=2)

    np.testing.assert_allclose(velocity, [[3.0], [5.0 / 1.5]])


def test_shooting_cone_is_the_angle_between_the_posts() -> None:
    ball = np.array([[42.5, 0.0]])  # 10 m out, centrally
    players = np.array([[[47.5, 0.0], [47.5, 1.8], [47.5, 2.0], [37.5, 0.0], [47.5, -1.8]]])

    inside = in_shooting_cone(players, ball)

    np.testing.assert_array_equal(inside, [[True, True, False, False, True]])


def test_each_trajectory_row_is_the_end_state_of_the_frames_so_far() -> None:
    tracking = drifting(seed=3)

    trajectory = end_state_trajectory(tracking, "Home")

    assert trajectory.shape == (N, len(FEATURE_NAMES))
    assert np.isnan(trajectory[: MIN_FRAMES - 1]).all()
    for frames in range(MIN_FRAMES, N + 1):
        cut = TrackingSequence(
            timestamps=tracking.timestamps[:frames],
            ball=tracking.ball[:frames],
            home_players=tracking.home_players[:frames],
            away_players=tracking.away_players[:frames],
        )
        expected = end_state_features(cut, "Home")
        np.testing.assert_array_equal(trajectory[frames - 1], expected)


def test_the_state_trajectory_ends_with_the_state() -> None:
    whole = situation("a", drifting(seed=4))
    end_state = distance()

    trajectory = end_state.state_trajectory(whole)

    np.testing.assert_array_equal(trajectory[-1], end_state.state(whole))
    assert np.isfinite(trajectory[MIN_FRAMES - 1 :]).all()


def test_too_short_a_situation_is_rejected() -> None:
    with pytest.raises(ValueError, match=f"at least {MIN_FRAMES} frames"):
        end_state_features(scene(n=MIN_FRAMES - 1), "Home")


def test_missing_ball_is_rejected() -> None:
    ball = np.tile(BALL, (N, 1))
    ball[3] = NAN

    with pytest.raises(MissingBallObservationError):
        end_state_features(scene(ball=ball), "Home")


def test_partly_observed_player_is_rejected() -> None:
    home = still(HOME)
    home[4, 3] = NAN

    with pytest.raises(MissingPlayerObservationError):
        end_state_features(scene(home=home), "Home")


def test_scales_are_positive_and_cover_every_feature() -> None:
    assert len(FEATURE_SCALES) == len(FEATURE_NAMES)
    assert (FEATURE_SCALES > 0).all()


def test_normalize_state_fills_undefined_carrier_features_then_divides_by_the_scales() -> None:
    raw = np.arange(1.0, len(FEATURE_NAMES) + 1)
    raw[FEATURE_NAMES.index("pressure")] = NAN

    state = normalize_state(raw)

    expected = raw.copy()
    expected[FEATURE_NAMES.index("pressure")] = UNDEFINED_VALUES["pressure"]
    np.testing.assert_allclose(state, expected / FEATURE_SCALES)
    assert np.isnan(raw[FEATURE_NAMES.index("pressure")])


def test_fit_scales_uses_each_features_spread_and_carrier_mean_where_defined() -> None:
    raw = np.ones((4, len(FEATURE_NAMES)))
    raw[:, FEATURE_NAMES.index("ball_x")] = [0.0, 0.0, 3.0, 3.0]
    raw[:, FEATURE_NAMES.index("pressure")] = [NAN, 2.0, 4.0, NAN]

    scales, undefined_values = fit_scales(raw)

    assert list(scales) == list(FEATURE_NAMES)
    assert list(undefined_values) == list(UNDEFINED_VALUES)
    assert scales["ball_x"] == 1.5
    assert scales["pressure"] == 1.0
    assert undefined_values["pressure"] == 3.0


def test_fit_scales_rounds_to_two_significant_figures() -> None:
    raw = np.zeros((2, len(FEATURE_NAMES)))
    raw[:, FEATURE_NAMES.index("ball_x")] = [0.0, 47.8528]
    raw[:, FEATURE_NAMES.index("goal_angle")] = [0.0, 0.5746]

    scales, _ = fit_scales(raw)

    assert scales["ball_x"] == 24.0
    assert scales["goal_angle"] == 0.29


def test_satisfies_the_distance_protocols() -> None:
    fn: DistanceFunction = distance()

    assert isinstance(fn, BatchDistanceFunction)


def test_identical_situations_have_zero_distance() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(1))

    value = distance()(a, b)

    assert value == 0.0


def test_distance_is_the_euclidean_distance_between_states() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    fn = distance(mirror_invariant=False)

    value = fn(a, b)

    assert value == pytest.approx(np.linalg.norm(fn.state(a) - fn.state(b)))


def test_distance_is_symmetric() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    fn = distance()

    there, back = fn(a, b), fn(b, a)

    assert there == pytest.approx(back)


def test_mirror_columns_are_the_y_features() -> None:
    names = [FEATURE_NAMES[column] for column in MIRROR_COLUMNS]

    assert names == [
        "ball_y",
        "ball_velocity_y",
        "att_centroid_y",
        "def_centroid_y",
        "att_centroid_velocity_y",
        "def_centroid_velocity_y",
    ]


def test_mirrored_tracking_negates_exactly_the_mirror_columns() -> None:
    a = situation("a", drifting(3))
    fn = distance()

    state, mirrored_state = fn.state(a), fn.state(replace(mirrored_situation(a), id="b"))

    expected = state.copy()
    expected[list(MIRROR_COLUMNS)] *= -1
    np.testing.assert_allclose(mirrored_state, expected, atol=1e-12)


def test_a_mirrored_copy_is_at_distance_zero_only_when_invariant() -> None:
    a = situation("a", drifting(4))
    b = replace(mirrored_situation(a), id="b")

    invariant, plain = distance()(a, b), distance(mirror_invariant=False)(a, b)

    assert invariant == pytest.approx(0.0, abs=1e-12)
    assert plain > 0.1


def test_player_order_does_not_change_the_distance() -> None:
    a = situation("a", drifting(5))
    shuffled = TrackingSequence(
        a.tracking.timestamps,
        a.tracking.ball,
        a.tracking.home_players[:, ::-1],
        a.tracking.away_players[:, [3, 0, 6, 1, 5, 2, 4]],
    )
    fn = distance()

    value = fn(a, situation("b", shuffled))

    assert value == pytest.approx(0.0, abs=1e-12)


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


def test_the_possessing_team_comes_from_the_lookup() -> None:
    a = situation("a", drifting(6))
    home, away = (
        EndStateDistance({("M", "a"): "Home"}),
        EndStateDistance({("M", "a"): "Away"}),
    )

    home_state, away_state = home.state(a), away.state(a)

    assert not np.allclose(home_state, away_state)


def test_a_situation_without_a_possessing_team_is_an_error() -> None:
    with pytest.raises(KeyError, match="no possessing team"):
        distance().state(situation("unknown", scene()))


def test_cache_computes_each_state_once_and_changes_no_distance() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    cached, uncached = distance(cache=True), distance()

    first, second = cached.state(a), cached.state(a)

    assert first is second
    assert uncached.state(a) is not uncached.state(a)
    assert cached(a, b) == uncached(a, b)


def test_distances_to_equals_per_pair_exactly() -> None:
    query = situation("a", drifting(1))
    candidates = [situation(sid, drifting(seed)) for seed, sid in enumerate(("b", "c", "d"), 2)]

    for fn in (distance(), distance(mirror_invariant=False)):
        expected = [fn(query, c) for c in candidates]

        distances = fn.distances_to(query, candidates)

        np.testing.assert_array_equal(distances, expected)


def test_is_a_one_frame_grouped_cost_distance() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    fn = distance(mirror_invariant=False)
    features = fn.frame_features(a)

    value = grouped_cost_dtw(
        features, fn.frame_features(b)[..., None], fn.cost_terms(len(FEATURE_NAMES)), fn.window
    )[0]

    assert isinstance(fn, GroupedCostDistance)
    assert features.shape == (1, len(FEATURE_NAMES)) and fn.window == 0
    assert value == fn(a, b)


def test_cost_terms_need_every_feature() -> None:
    with pytest.raises(ValueError, match="feature columns"):
        distance().cost_terms(len(FEATURE_NAMES) - 1)


def test_distances_to_no_candidates_still_checks_the_query() -> None:
    with pytest.raises(KeyError, match="no possessing team"):
        distance().distances_to(situation("unknown", scene()), [])


def test_the_corpus_scaling_is_the_fitted_constants() -> None:
    scaling = CORPUS_SCALING

    assert scaling.scales == tuple(FEATURE_SCALES)
    assert scaling.undefined_values == UNDEFINED_VALUES


def test_a_scaling_needs_a_scale_for_every_feature() -> None:
    with pytest.raises(ValueError, match="need 37 scales"):
        EndStateScaling((1.0,) * (len(FEATURE_NAMES) - 1), UNDEFINED_VALUES)


def test_a_scaling_names_the_features_without_a_positive_scale() -> None:
    scales = [1.0] * len(FEATURE_NAMES)
    scales[FEATURE_NAMES.index("carrier_assigned")] = 0.0

    with pytest.raises(ValueError, match=r"\['carrier_assigned'\] are not"):
        EndStateScaling(tuple(scales), UNDEFINED_VALUES)


def test_fit_scaling_holds_what_fit_scales_returns() -> None:
    raw = np.random.default_rng(0).normal(3.0, 2.0, (50, len(FEATURE_NAMES)))

    scaling = fit_scaling(raw)

    scales, undefined_values = fit_scales(raw)
    assert scaling.scales == tuple(scales.values())
    assert scaling.undefined_values == undefined_values


def test_another_scaling_divides_by_its_own_scales_and_fills_its_own_values() -> None:
    raw = np.arange(1.0, len(FEATURE_NAMES) + 1)
    raw[FEATURE_NAMES.index("pressure")] = NAN
    scaling = EndStateScaling(
        tuple(np.full(len(FEATURE_NAMES), 2.0)), dict.fromkeys(UNDEFINED_VALUES, 4.0)
    )

    state = normalize_state(raw, scaling)

    expected = raw / 2.0
    expected[FEATURE_NAMES.index("pressure")] = 2.0
    np.testing.assert_allclose(state, expected)


def test_scaling_parameters_name_every_scale_and_undefined_value() -> None:
    parameters = CORPUS_SCALING.parameters()

    assert parameters["scale:ball_x"] == FEATURES["ball_x"]
    assert parameters["undefined:pressure"] == UNDEFINED_VALUES["pressure"]
    assert len(parameters) == len(FEATURE_NAMES) + len(UNDEFINED_VALUES)


def test_the_distance_uses_its_scaling() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    doubled = EndStateScaling(
        tuple(2 * scale for scale in CORPUS_SCALING.scales), CORPUS_SCALING.undefined_values
    )

    plain, scaled = distance()(a, b), distance(scaling=doubled)(a, b)

    assert scaled == pytest.approx(plain / 2)


def test_precomputed_raw_states_are_used_in_place_of_the_tracking() -> None:
    a, b = situation("a", drifting(1)), situation("b", drifting(2))
    raw_states = {("M", "a"): end_state_features(b.tracking, "Home")}

    value = distance(raw_states=raw_states)(a, b)

    assert value == 0.0
