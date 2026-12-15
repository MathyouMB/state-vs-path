from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from distance_similarity_functions import (
    NAMED_SPECS,
    DistanceFunction,
    FlaggedDtwDistance,
    distance_from_spec,
    named_distance,
    spec_with,
)
from distance_similarity_functions.composed import (
    Representation,
    reference_frame_costs,
    shape_features,
)
from distance_similarity_functions.features import (
    CLOSING_SPEED,
    DEFAULT_MAX_CARRIER_DISTANCE_M,
    DEFAULT_VELOCITY_LAG_FRAMES,
    DEFENSIVE_PRESSURE,
    OFFENSIVE_SUPPORT,
    MissingPlayerObservationError,
    feature_columns,
    group_features,
    validated_frames,
)
from pitch_orientation import normalize_window
from soccer_situation_domain import (
    Possession,
    PossessionSegment,
    Situation,
    SituationWindow,
    TrackingSequence,
    situation_key,
)

NAN = float("nan")
REAL_GAMES = Path(__file__).resolve().parents[4] / "data/raw/metrica/data"
PRESSURE, SUPPORT_NEAREST, SUPPORT_MEAN3, CLOSING = range(4)
SPEC = NAMED_SPECS["interaction"]
SHAPE_COLUMNS = len(NAMED_SPECS["multi_agent"].features)
CARRIER_FEATURES = group_features((DEFENSIVE_PRESSURE, OFFENSIVE_SUPPORT, CLOSING_SPEED))
INTERACTION_FEATURE_NAMES = tuple(feature.name for feature in CARRIER_FEATURES)
WEIGHT_GROUPS = {
    "pressure": "defensive_pressure",
    "support": "offensive_support",
    "closing_speed": "closing_speed",
    "carrier_status": "carrier_status",
}
NO_INTERACTION = dict.fromkeys(WEIGHT_GROUPS, 0.0)
assert INTERACTION_FEATURE_NAMES == (
    "pressure",
    "support_nearest",
    "support_mean3",
    "closing_speed",
)

# Home (in possession, attacking +x): carrier at (0.5, 0), keeper and 3 far-away players.
# Teammates at 3, 4 and 5 m from the carrier.
HOME = np.array(
    [[-50, 0], [0.5, 0], [3.5, 0], [0.5, 4], [0.5, -5], [-30, 20], [-30, -20]], dtype=float
)
# Away (defending the +x goal): nearest opponent 5 m from the carrier (3-4-5 triangle).
AWAY = np.array([[50, 0], [3.5, 4], [30, 10], [30, -10], [20, 25], [20, -25], [40, 0]], float)


def scene(n=10, ball=(0.0, 0.0), home=HOME, away=AWAY, dt=0.04) -> TrackingSequence:
    def frames(x):
        x = np.asarray(x, float)
        return np.repeat(x[None], n, axis=0).copy() if x.ndim == 2 else x.copy()

    ball = np.asarray(ball, float)
    return TrackingSequence(
        timestamps=np.arange(n) * dt,
        ball=np.repeat(ball[None], n, axis=0) if ball.ndim == 1 else ball.copy(),
        home_players=frames(home),
        away_players=frames(away),
    )


def situation(sid: str, seq: TrackingSequence, period: int = 1) -> Situation:
    return Situation(sid, "M", period, seq)


@dataclass(frozen=True)
class CarrierFeatures:
    """The carrier features of every frame, and the carrier and its distance to the ball."""

    values: np.ndarray  # (T, 4) in INTERACTION_FEATURE_NAMES order; NaN = undefined
    carrier: np.ndarray  # (T,) index into the possessing team's observed players; -1 = none
    carrier_distance: np.ndarray

    @property
    def assigned(self) -> np.ndarray:
        return self.carrier >= 0


def interaction_features(
    seq: TrackingSequence,
    possessing_team: str,
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
) -> CarrierFeatures:
    """The carrier features, checking the tracking as the distance does."""
    frames = validated_frames(seq, possessing_team, max_carrier_distance, velocity_lag_frames)
    shape_features(frames)
    values = feature_columns(frames, CARRIER_FEATURES)
    return CarrierFeatures(values, frames.carrier.astype(np.int64), frames.carrier_distance)


def carrier_features(fn: FlaggedDtwDistance, s: Situation) -> CarrierFeatures:
    team = fn.possessing_teams[situation_key(s)]
    return interaction_features(
        s.tracking, team, fn.spec.max_carrier_distance, fn.spec.velocity_lag_frames
    )


def scale_overrides(
    pressure_m: float | None = None,
    support_m: float | None = None,
    closing_speed_ms: float | None = None,
) -> dict[str, float]:
    """Feature scales by the old field names: support_m scales both support features."""
    pairs = [
        ("pressure", pressure_m),
        ("support_nearest", support_m),
        ("support_mean3", support_m),
        ("closing_speed", closing_speed_ms),
    ]
    return {name: scale for name, scale in pairs if scale is not None}


def distance(
    window: int | None = None,
    interaction_weights: dict[str, float] | None = None,
    scales: dict[str, float] | None = None,
    cache: bool = False,
    last_frames: int | None = None,
) -> FlaggedDtwDistance:
    """Home in possession for every test situation id; weights by the old field names."""
    teams = {("M", sid): "Home" for sid in ("a", "b", "c")}
    weights = {WEIGHT_GROUPS[name]: w for name, w in (interaction_weights or {}).items()}
    spec = spec_with(SPEC, band_frames=window, weights=weights, scales=scales)
    built = distance_from_spec(spec, teams, cache=cache, last_frames=last_frames)
    assert isinstance(built, FlaggedDtwDistance)
    return built


def interaction_columns(fn: FlaggedDtwDistance, s: Situation) -> np.ndarray:
    """The scaled carrier features of the situation's representation."""
    return fn.representation(s).features[:, SHAPE_COLUMNS:]


def frame_costs(fn: FlaggedDtwDistance, a: Representation, b: Representation) -> np.ndarray:
    return reference_frame_costs(a, b, fn.spec.cost_terms, fn.flag_weight)


def approaching_defender(n: int, step: float) -> np.ndarray:
    """Away players over n frames; the nearest opponent moves `step` m/frame toward -x."""
    away = np.repeat(AWAY[None], n, axis=0).copy()
    away[:, 1] = np.column_stack([10.5 - step * np.arange(n), np.zeros(n)])  # along y = 0
    return away


def test_pressure_and_support_match_hand_calculation() -> None:
    f = interaction_features(scene(), "Home")

    assert f.assigned.all()
    np.testing.assert_allclose(f.carrier_distance, 0.5)
    np.testing.assert_allclose(f.values[:, PRESSURE], 5.0)  # sqrt(3^2 + 4^2)
    np.testing.assert_allclose(f.values[:, SUPPORT_NEAREST], 3.0)
    np.testing.assert_allclose(f.values[:, SUPPORT_MEAN3], 4.0)  # mean(3, 4, 5)


def test_closing_speed_approaching_vs_retreating() -> None:
    n = 10

    toward = interaction_features(scene(n, away=approaching_defender(n, 0.1)), "Home")
    away = interaction_features(scene(n, away=approaching_defender(n, -0.1)), "Home")

    # 0.1 m/frame over 0.04 s/frame = 2.5 m/s; first 5 frames have no past to compare to.
    assert np.isnan(toward.values[:5, CLOSING]).all()
    np.testing.assert_allclose(toward.values[5:, CLOSING], 2.5)
    np.testing.assert_allclose(away.values[5:, CLOSING], -2.5)


def test_closing_speed_uses_timestamps_and_lag() -> None:
    n = 10
    seq = scene(n, away=approaching_defender(n, 0.1), dt=0.1)  # 10 Hz

    f = interaction_features(seq, "Home", velocity_lag_frames=2)

    # Lag 2 frames = 0.2 s; distance shrinks 0.2 m in that time -> 1.0 m/s.
    assert np.isnan(f.values[:2, CLOSING]).all()
    np.testing.assert_allclose(f.values[2:, CLOSING], 1.0)


def test_closing_speed_follows_uneven_timestamps() -> None:
    n = 10
    seq = scene(n, away=approaching_defender(n, 0.1), dt=0.1)  # 10 Hz
    seq.timestamps[:] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]  # uneven spacing

    f = interaction_features(seq, "Home", velocity_lag_frames=1)

    np.testing.assert_allclose(f.values[1:5, CLOSING], 1.0)
    np.testing.assert_allclose(f.values[5:, CLOSING], 0.5)


def test_closing_speed_follows_the_same_pair_of_players() -> None:
    # A second opponent appears close by at frame 5; closing speed compares the new
    # nearest opponent's distance now with that same player's distance 5 frames ago.
    n = 6
    away = np.repeat(AWAY[None], n, axis=0).copy()
    away[:, 2] = [30, 10]
    away[5, 2] = [0.5, 3]  # 3 m from the carrier at frame 5 only
    before = np.hypot(30 - 0.5, 10)

    f = interaction_features(scene(n, away=away), "Home")

    assert f.values[5, PRESSURE] == pytest.approx(3.0)
    assert f.values[5, CLOSING] == pytest.approx((before - 3.0) / 0.2)


def test_only_past_frames_are_used() -> None:
    n = 10
    changed_future = approaching_defender(n, 0.1)
    changed_future[7:, 1] = [40.0, 0.0]

    full = interaction_features(scene(n, away=approaching_defender(n, 0.1)), "Home")
    partial = interaction_features(scene(n, away=changed_future), "Home")

    np.testing.assert_array_equal(full.values[:7], partial.values[:7])


def test_ball_far_from_attackers_is_unassigned_not_zero() -> None:
    ball = np.zeros((10, 2))
    ball[3:6] = [10.0, 10.0]  # pass in flight: > 2 m from every attacker

    f = interaction_features(scene(ball=ball), "Home")

    assert f.assigned.tolist() == [True] * 3 + [False] * 3 + [True] * 4
    assert (f.carrier[3:6] == -1).all()
    assert np.isnan(f.values[3:6]).all()
    assert not np.isnan(f.values[[0, 1, 2], :3]).any()


def test_carrier_threshold_is_configurable() -> None:
    seq = scene(ball=(0.5, 3.0))  # 3 m from the carrier slot, 1 m from the (0.5, 4) teammate

    strict = interaction_features(seq, "Home", max_carrier_distance=0.5)
    f = interaction_features(seq, "Home", max_carrier_distance=1.0)

    assert strict.assigned.sum() == 0
    assert f.assigned.all()
    np.testing.assert_allclose(f.values[:, SUPPORT_NEAREST], 4.0)  # now carrier is (0.5, 4)


def test_unassigned_frames_compare_consistently() -> None:
    ball = np.zeros((10, 2))
    ball[3:6] = [10.0, 10.0]
    uncertain = situation("a", scene(ball=ball))
    certain = situation("b", scene())
    with_status = distance(interaction_weights={"carrier_status": 1.0})

    for fn in (distance(), with_status):
        assert fn(uncertain, uncertain) == 0.0  # NaN never leaks into the score
        assert np.isfinite(fn(uncertain, certain)) and fn(uncertain, certain) > 0
    # Opt-in carrier_status adds a cost for carrier present vs absent.
    assert with_status(uncertain, certain) > distance()(uncertain, certain)


def test_carrier_status_has_no_weight_by_default() -> None:
    weight = distance().flag_weight

    assert weight == 0.0


def test_default_uses_carrier_status_only_as_a_mask() -> None:
    ball = np.zeros((10, 2))
    ball[3:6] = [10.0, 10.0]
    fn = distance(window=0)
    a = fn.representation(situation("a", scene(ball=ball)))
    closer_support = HOME.copy()
    closer_support[2] = [1.5, 0]  # nearest teammate 1 m instead of 3 m
    b = fn.representation(situation("b", scene(home=closer_support)))
    shape_only = distance(window=0, interaction_weights=NO_INTERACTION)

    costs = frame_costs(fn, a, b)
    shape_costs = frame_costs(shape_only, a, b)

    # Where one side has no carrier, interaction groups drop out: shape-only cost.
    np.testing.assert_allclose(costs[3:6], shape_costs[3:6])
    # Where both have a carrier, interaction groups take part.
    both = np.ix_([6, 7, 8, 9], [6, 7, 8, 9])
    assert not np.allclose(costs[both], shape_costs[both])


def test_frame_pair_drops_undefined_groups_and_renormalises() -> None:
    ball = np.zeros((10, 2))
    ball[:] = [10.0, 10.0]  # never assigned
    fn = distance(window=0)
    rep = fn.representation(situation("a", scene(ball=ball)))

    costs = frame_costs(fn, rep, rep)

    assert np.isfinite(costs).all()
    np.testing.assert_allclose(np.diag(costs), 0.0)


def test_satisfies_distance_function_protocol() -> None:
    fn: DistanceFunction = distance()

    result = fn(situation("a", scene()), situation("b", scene(ball=(0.6, 0.1))))

    assert isinstance(result, float) and result > 0


def test_identical_situations_have_zero_distance() -> None:
    seq = scene(away=approaching_defender(10, 0.1))

    result = distance()(situation("a", seq), situation("b", seq))

    assert result == 0.0


def test_player_order_does_not_change_distance() -> None:
    seq = scene(away=approaching_defender(10, 0.1))
    rng = np.random.default_rng(3)
    shuffled = TrackingSequence(
        seq.timestamps,
        seq.ball,
        seq.home_players[:, rng.permutation(7)],
        seq.away_players[:, rng.permutation(7)],
    )
    fn = distance()
    other = situation("c", scene())

    features = carrier_features(fn, situation("a", seq)).values
    shuffled_features = carrier_features(fn, situation("b", shuffled)).values
    result, shuffled_result = fn(situation("a", seq), other), fn(situation("b", shuffled), other)

    np.testing.assert_allclose(features, shuffled_features)
    assert result == pytest.approx(shuffled_result)


def test_increased_pressure_increases_distance() -> None:
    def with_defender_at(x, y):
        away = AWAY.copy()
        away[1] = [x, y]
        return situation("b", scene(away=away))

    base = situation("a", scene())
    fn = distance()
    shape_only = distance(interaction_weights=NO_INTERACTION)
    tight = with_defender_at(0.5 + 1.2, 1.6)  # 2 m from the carrier instead of 5 m
    tighter = with_defender_at(0.5 + 0.6, 0.8)  # 1 m

    to_tight, to_tighter = fn(base, tight), fn(base, tighter)
    shape_only_to_tight = shape_only(base, tight)

    assert to_tighter > to_tight > 0
    # The interaction features add distance beyond the small shape change.
    assert to_tight > shape_only_to_tight


def test_teammate_support_is_measured_from_the_carrier() -> None:
    home = HOME.copy()
    home[2] = [1.5, 0]  # nearest teammate 1 m away instead of 3 m

    f = interaction_features(scene(home=home), "Home")

    np.testing.assert_allclose(f.values[:, SUPPORT_NEAREST], 1.0)
    np.testing.assert_allclose(f.values[:, SUPPORT_MEAN3], (1 + 4 + 5) / 3)


def test_teammate_support_affects_distance() -> None:
    home = HOME.copy()
    home[2] = [1.5, 0]  # nearest teammate 1 m away instead of 3 m
    support_only = {"pressure": 0, "support": 1, "closing_speed": 0, "carrier_status": 0}
    no_interaction = NO_INTERACTION
    a, b = situation("a", scene()), situation("b", scene(home=home))

    with_support = distance(interaction_weights=support_only)(a, b)
    without = distance(interaction_weights=no_interaction)(a, b)

    assert with_support > without


def test_approaching_vs_retreating_defender_distance() -> None:
    a = situation("a", scene(away=approaching_defender(10, 0.1)))
    b = situation("b", scene(away=approaching_defender(10, -0.1)))
    closing_only = {"pressure": 0, "support": 0, "closing_speed": 1, "carrier_status": 0}

    with_closing = distance(interaction_weights=closing_only)(a, b)
    without = distance(interaction_weights=NO_INTERACTION)(a, b)

    assert with_closing > without


def test_zero_interaction_weights_reduce_to_multi_agent() -> None:
    a = situation("a", scene(away=approaching_defender(10, 0.1)))
    b = situation("b", scene(ball=(0.7, -0.2)))
    teams = {("M", "a"): "Home", ("M", "b"): "Home"}
    off = {WEIGHT_GROUPS[name]: weight for name, weight in NO_INTERACTION.items()}

    interaction = distance_from_spec(spec_with(SPEC, weights=off), teams)(a, b)
    multi_agent = named_distance("multi_agent", teams)(a, b)

    assert interaction == pytest.approx(multi_agent)


def test_possessing_team_comes_from_lookup() -> None:
    seq = scene()
    fn = named_distance("interaction", {("M", "h"): "Home", ("M", "w"): "Away"})

    home = carrier_features(fn, situation("h", seq))
    away = carrier_features(fn, situation("w", seq))

    assert home.assigned.all()
    # Away in possession: no Away player is near the ball -> no carrier.
    assert not away.assigned.any()


def test_a_situation_without_a_possessing_team_is_an_error() -> None:
    seq = scene()
    fn = named_distance("interaction", {("M", "h"): "Home", ("M", "w"): "Away"})

    with pytest.raises(KeyError, match="no possessing team"):
        fn(situation("x", seq), situation("h", seq))


def test_orientation_normalized_equivalents_are_equal() -> None:
    first = scene(away=approaching_defender(10, 0.1))
    second = TrackingSequence(
        first.timestamps, -first.ball, -first.home_players, -first.away_players
    )
    directions = {(1, "Home"): 1, (2, "Home"): -1}

    def oriented(seq, period):
        possession = Possession("p", "M", period, "Home", seq)
        segment = PossessionSegment(possession, 1, 10, (), "SET PIECE", "BALL OUT")
        sit = Situation(f"s{period}", "M", period, seq)
        return normalize_window(SituationWindow(sit, seq, segment, 1, 10), directions).situation

    fn = named_distance("interaction", {("M", "s1"): "Home", ("M", "s2"): "Home"})
    a, b = oriented(first, 1), oriented(second, 2)

    np.testing.assert_allclose(carrier_features(fn, a).values, carrier_features(fn, b).values)
    assert fn(a, b) == pytest.approx(0.0)


def test_missing_player_observations_are_rejected() -> None:
    seq = scene()
    seq.home_players[4, 2] = NAN

    with pytest.raises(MissingPlayerObservationError):
        interaction_features(seq, "Home")


@pytest.mark.parametrize(
    "kwargs",
    [{"max_carrier_distance": 0}, {"velocity_lag_frames": 0}, {"velocity_lag_frames": 1.5}],
)
def test_invalid_settings_rejected(kwargs) -> None:
    with pytest.raises(ValueError):
        interaction_features(scene(), "Home", **kwargs)


def test_invalid_weights_rejected() -> None:
    with pytest.raises(ValueError, match="weight"):
        distance(interaction_weights={"pressure": -1})


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_real_situations_have_finite_distances() -> None:
    from dataset_loaders.metrica import load_match
    from pitch_orientation import infer_attacking_directions
    from segmentation import extract_situations, segment_possessions

    match = load_match(REAL_GAMES / "Sample_Game_1")
    directions = infer_attacking_directions(match.tracking)
    windows = [
        normalize_window(w, directions)
        for w in extract_situations(segment_possessions(match)).windows[:6]
    ]
    fn = named_distance(
        "interaction",
        {(w.situation.match_id, w.situation.id): w.segment.possession.team_id for w in windows},
    )

    for w in windows:
        f = carrier_features(fn, w.situation)

        assert f.assigned.any()
        assert np.isnan(f.values[~f.assigned]).all()
        assert np.isfinite(fn(w.situation, windows[0].situation))


def test_default_scales_are_local() -> None:
    columns = [SPEC.feature_names.index(name) for name in INTERACTION_FEATURE_NAMES]

    scales = SPEC.feature_scales[columns]

    np.testing.assert_array_equal(scales, [10.0, 20.0, 20.0, 10.0])


def test_representation_divides_raw_features_by_scales() -> None:
    seq = scene(away=approaching_defender(10, 0.1))
    raw = interaction_features(seq, "Home").values

    for pressure_m, support_m, closing_speed_ms in (
        (10.0, 20.0, 10.0),
        (125.0, 125.0, 20.0),
        (1.0, 2.0, 4.0),
    ):
        scales = scale_overrides(pressure_m, support_m, closing_speed_ms)
        columns = interaction_columns(distance(scales=scales), situation("a", seq))

        np.testing.assert_allclose(
            columns, raw / [pressure_m, support_m, support_m, closing_speed_ms]
        )


def test_representation_with_default_scales_by_hand() -> None:
    seq = scene(away=approaching_defender(10, 0.1))

    columns = interaction_columns(distance(), situation("a", seq))

    # Pressure 10 m / 10 m, support 3 m and 4 m / 20 m.
    np.testing.assert_allclose(columns[0, :3], [1.0, 0.15, 0.2], atol=1e-9)
    np.testing.assert_allclose(columns[5:, 3], 0.25)  # 2.5 m/s / 10 m/s


@pytest.mark.parametrize("bad", [{"pressure_m": 0}, {"support_m": -1}, {"closing_speed_ms": NAN}])
def test_invalid_scales_rejected(bad) -> None:
    with pytest.raises(ValueError, match="scale"):
        distance(scales=scale_overrides(**bad))


def test_cache_computes_each_representation_once_and_changes_no_distance() -> None:
    a, b = situation("a", scene()), situation("b", scene(home=HOME + np.array([1.0, 0.0])))
    cached, uncached = distance(cache=True), distance()

    first, second = cached.representation(a), cached.representation(a)
    first_uncached, second_uncached = uncached.representation(a), uncached.representation(a)

    assert first is second
    assert first_uncached is not second_uncached
    assert cached(a, b) == uncached(a, b)
    assert cached(b, a) == uncached(b, a)


def test_cache_is_off_by_default() -> None:
    fn = distance()

    assert fn.cache is False


def test_distances_to_equals_per_pair_exactly_including_undefined_frames() -> None:
    n = 12
    query = situation("a", scene(n=n, away=approaching_defender(n, 0.3)))
    loose = scene(n=n, ball=(30.0, 30.0))  # nobody near the ball: interactions undefined
    candidates = [
        situation("b", scene(n=n, away=approaching_defender(n, -0.2))),
        situation("c", loose),
    ]

    for fn in (
        distance(),
        distance(window=2),
        distance(interaction_weights={"pressure": 0.0}),
        distance(interaction_weights={"carrier_status": 1.0}),
    ):
        expected = [fn(query, c) for c in candidates]

        distances = fn.distances_to(query, candidates)

        np.testing.assert_array_equal(distances, expected)
