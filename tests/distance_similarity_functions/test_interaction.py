from pathlib import Path

import numpy as np
import pytest

from distance_similarity_functions.base import DistanceFunction
from distance_similarity_functions.interaction import (
    INTERACTION_FEATURE_NAMES,
    InteractionAwareDistance,
    InteractionScales,
    InteractionWeights,
    interaction_features,
)
from distance_similarity_functions.multi_agent import (
    MissingPlayerObservationError,
    MultiAgentDistance,
)
from pitch_orientation.attacking_direction import normalize_window
from segmentation.possessions import PossessionSegment
from segmentation.situations import SituationWindow
from soccer_situation_domain.situation import Possession, Situation
from soccer_situation_domain.tracking import TrackingSequence

NAN = float("nan")
REAL_GAMES = Path(__file__).resolve().parents[2] / "data/raw/metrica/data"
PRESSURE, SUPPORT_NEAREST, SUPPORT_MEAN3, CLOSING = range(4)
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


def distance(**kwargs) -> InteractionAwareDistance:
    teams = {("M", sid): "Home" for sid in ("a", "b", "c")}
    return InteractionAwareDistance(teams, **kwargs)


def approaching_defender(n: int, step: float) -> np.ndarray:
    """Away players over n frames; the nearest opponent moves `step` m/frame toward -x."""
    away = np.repeat(AWAY[None], n, axis=0).copy()
    away[:, 1] = np.column_stack([10.5 - step * np.arange(n), np.zeros(n)])  # along y = 0
    return away


# --- hand-computed features ------------------------------------------------------------------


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


# --- uncertain carrier ------------------------------------------------------------------------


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
    with_status = distance(interaction_weights=InteractionWeights(carrier_status=1.0))

    for fn in (distance(), with_status):
        assert fn(uncertain, uncertain) == 0.0  # NaN never leaks into the score
        assert np.isfinite(fn(uncertain, certain)) and fn(uncertain, certain) > 0
    # Opt-in carrier_status adds a cost for carrier present vs absent.
    assert with_status(uncertain, certain) > distance()(uncertain, certain)


def test_carrier_status_has_no_weight_by_default() -> None:
    weights = InteractionWeights()

    assert weights.carrier_status == 0.0


def test_default_uses_carrier_status_only_as_a_mask() -> None:
    ball = np.zeros((10, 2))
    ball[3:6] = [10.0, 10.0]
    fn = distance(window=0)
    a = fn.representation(situation("a", scene(ball=ball)))
    closer_support = HOME.copy()
    closer_support[2] = [1.5, 0]  # nearest teammate 1 m instead of 3 m
    b = fn.representation(situation("b", scene(home=closer_support)))
    teams = {("M", "a"): "Home", ("M", "b"): "Home"}
    shape_only = InteractionAwareDistance(
        teams, window=0, interaction_weights=InteractionWeights(0, 0, 0, 0)
    )

    costs = fn.frame_costs(a, b)
    shape_costs = shape_only.frame_costs(a, b)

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

    costs = fn.frame_costs(rep, rep)

    assert np.isfinite(costs).all()
    np.testing.assert_allclose(np.diag(costs), 0.0)


# --- distance ----------------------------------------------------------------------------------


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

    features = fn.features(situation("a", seq)).values
    shuffled_features = fn.features(situation("b", shuffled)).values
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
    shape_only = distance(interaction_weights=InteractionWeights(0, 0, 0, 0))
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
    support_only = InteractionWeights(pressure=0, support=1, closing_speed=0, carrier_status=0)
    no_interaction = InteractionWeights(0, 0, 0, 0)
    a, b = situation("a", scene()), situation("b", scene(home=home))

    with_support = distance(interaction_weights=support_only)(a, b)
    without = distance(interaction_weights=no_interaction)(a, b)

    assert with_support > without


def test_approaching_vs_retreating_defender_distance() -> None:
    a = situation("a", scene(away=approaching_defender(10, 0.1)))
    b = situation("b", scene(away=approaching_defender(10, -0.1)))
    closing_only = InteractionWeights(pressure=0, support=0, closing_speed=1, carrier_status=0)

    with_closing = distance(interaction_weights=closing_only)(a, b)
    without = distance(interaction_weights=InteractionWeights(0, 0, 0, 0))(a, b)

    assert with_closing > without


def test_zero_interaction_weights_reduce_to_multi_agent() -> None:
    a = situation("a", scene(away=approaching_defender(10, 0.1)))
    b = situation("b", scene(ball=(0.7, -0.2)))
    teams = {("M", "a"): "Home", ("M", "b"): "Home"}
    off = InteractionWeights(0, 0, 0, 0)

    interaction = InteractionAwareDistance(teams, interaction_weights=off)(a, b)
    multi_agent = MultiAgentDistance(teams)(a, b)

    assert interaction == pytest.approx(multi_agent)


def test_possessing_team_comes_from_lookup() -> None:
    seq = scene()
    fn = InteractionAwareDistance({("M", "h"): "Home", ("M", "w"): "Away"})

    home = fn.features(situation("h", seq))
    away = fn.features(situation("w", seq))

    assert home.assigned.all()
    # Away in possession: no Away player is near the ball -> no carrier.
    assert not away.assigned.any()


def test_a_situation_without_a_possessing_team_is_an_error() -> None:
    seq = scene()
    fn = InteractionAwareDistance({("M", "h"): "Home", ("M", "w"): "Away"})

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

    fn = InteractionAwareDistance({("M", "s1"): "Home", ("M", "s2"): "Home"})
    a, b = oriented(first, 1), oriented(second, 2)

    np.testing.assert_allclose(fn.features(a).values, fn.features(b).values)
    assert fn(a, b) == pytest.approx(0.0)


# --- validation / missing data ------------------------------------------------------------------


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
    with pytest.raises(ValueError, match="weights"):
        InteractionWeights(pressure=-1)


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_real_situations_have_finite_distances() -> None:
    from dataset_loaders.sources.metrica import load_match
    from pitch_orientation.attacking_direction import infer_attacking_directions
    from segmentation.possessions import segment_possessions
    from segmentation.situations import extract_situations

    match = load_match(REAL_GAMES / "Sample_Game_1")
    directions = infer_attacking_directions(match.tracking)
    windows = [
        normalize_window(w, directions)
        for w in extract_situations(segment_possessions(match)).windows[:6]
    ]
    fn = InteractionAwareDistance(
        {(w.situation.match_id, w.situation.id): w.segment.possession.team_id for w in windows}
    )

    for w in windows:
        f = fn.features(w.situation)

        assert f.assigned.any()
        assert np.isnan(f.values[~f.assigned]).all()
        assert np.isfinite(fn(w.situation, windows[0].situation))


# --- normalisation scales --------------------------------------------------------------------


def test_default_scales_are_local() -> None:
    scales = InteractionScales()

    assert (scales.pressure_m, scales.support_m, scales.closing_speed_ms) == (10.0, 20.0, 10.0)
    np.testing.assert_array_equal(scales.as_array(), [10.0, 20.0, 20.0, 10.0])


def test_representation_divides_raw_features_by_scales() -> None:
    seq = scene(away=approaching_defender(10, 0.1))
    raw = interaction_features(seq, "Home").values

    for scales in (
        InteractionScales(),
        InteractionScales(125.0, 125.0, 20.0),
        InteractionScales(1.0, 2.0, 4.0),
    ):
        rep = distance(scales=scales).representation(situation("a", seq))

        np.testing.assert_allclose(rep.interaction, raw / scales.as_array())


def test_representation_with_default_scales_by_hand() -> None:
    seq = scene(away=approaching_defender(10, 0.1))

    rep = distance().representation(situation("a", seq))

    # Pressure 10 m / 10 m, support 3 m and 4 m / 20 m.
    np.testing.assert_allclose(rep.interaction[0, :3], [1.0, 0.15, 0.2], atol=1e-9)
    np.testing.assert_allclose(rep.interaction[5:, 3], 0.25)  # 2.5 m/s / 10 m/s


@pytest.mark.parametrize("bad", [{"pressure_m": 0}, {"support_m": -1}, {"closing_speed_ms": NAN}])
def test_invalid_scales_rejected(bad) -> None:
    with pytest.raises(ValueError, match="scale"):
        InteractionScales(**bad)


# --- representation cache -----------------------------------------------------------------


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


# --- batched distances ---------------------------------------------------------------------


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
        distance(interaction_weights=InteractionWeights(pressure=0.0)),
        distance(interaction_weights=InteractionWeights(carrier_status=1.0)),
    ):
        expected = [fn(query, c) for c in candidates]

        distances = fn.distances_to(query, candidates)

        np.testing.assert_array_equal(distances, expected)
