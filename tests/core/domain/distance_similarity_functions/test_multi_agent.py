from pathlib import Path

import numpy as np
import pytest

from distance_similarity_functions import (
    NAMED_SPECS,
    DistanceFunction,
    DtwDistance,
    MissingBallObservationError,
    distance_from_spec,
    named_distance,
    spec_with,
)
from distance_similarity_functions.composed import possessing_team, shape_features
from distance_similarity_functions.features import (
    MIN_PLAYERS_PER_TEAM,
    MissingPlayerObservationError,
    observed_teams,
    validated_frames,
)
from pitch_orientation import normalize_window
from soccer_situation_domain import (
    Possession,
    PossessionSegment,
    Situation,
    SituationWindow,
    TrackingSequence,
)

NAN = float("nan")
N = 30
REAL_GAMES = Path(__file__).resolve().parents[4] / "data/raw/metrica/data"


def team(rng, keeper_x: float, spread: float = 15.0, shift: float = 0.0, n: int = N):
    """(n, 11, 2): a goalkeeper at keeper_x and 10 outfield players drifting slowly."""
    start = np.column_stack([rng.uniform(-25, 25, 10) + shift, rng.uniform(-1, 1, 10) * spread])
    drift = np.cumsum(rng.normal(scale=0.1, size=(n, 10, 2)), axis=0)
    outfield = start[None] + drift
    keeper = np.tile([keeper_x, 0.0], (n, 1, 1))
    return np.concatenate([keeper, outfield], axis=1)


def tracking(seed: int = 0, home=None, away=None, ball=None) -> TrackingSequence:
    rng = np.random.default_rng(seed)
    return TrackingSequence(
        timestamps=np.arange(N) * 0.04,
        ball=np.column_stack([np.linspace(-10, 20, N), np.linspace(0, 5, N)])
        if ball is None
        else ball,
        home_players=team(rng, -48.0) if home is None else home,  # Home attacks +x
        away_players=team(rng, 48.0) if away is None else away,
    )


def situation(sid: str, seq: TrackingSequence, period: int = 1) -> Situation:
    return Situation(sid, "M", period, seq)


SPEC = NAMED_SPECS["multi_agent"]
FEATURE_NAMES = SPEC.feature_names
FEATURE_SCALES = SPEC.feature_scales
GROUP_OF_WEIGHT = {
    "ball": "ball_position",
    "centroids": "team_centroids",
    "compactness": "team_compactness",
    "extent": "team_extent",
    "defensive_line": "defensive_line",
}


def team_shape_features(seq: TrackingSequence, possessing_team: str) -> np.ndarray:
    """The raw ball and team-shape features, checking the tracking as the distance does."""
    return shape_features(validated_frames(seq, possessing_team))


def distance(
    window: int | None = None,
    weights: dict[str, float] | None = None,
    cache: bool = False,
    last_frames: int | None = None,
) -> DtwDistance:
    """Home in possession for every test situation id; weights by the old field names."""
    teams = {("M", sid): "Home" for sid in ("a", "b", "c", "o", "s1", "s2")}
    groups = {GROUP_OF_WEIGHT[name]: weight for name, weight in (weights or {}).items()}
    spec = spec_with(SPEC, band_frames=window, weights=groups)
    built = distance_from_spec(spec, teams, cache=cache, last_frames=last_frames)
    assert isinstance(built, DtwDistance)
    return built


def test_satisfies_distance_function_protocol() -> None:
    fn: DistanceFunction = distance()

    result = fn(situation("a", tracking(0)), situation("b", tracking(1)))

    assert isinstance(result, float) and result > 0


def test_identical_situations_have_zero_distance() -> None:
    seq = tracking(0)

    result = distance()(situation("a", seq), situation("b", seq))

    assert result == 0.0


def test_distance_is_symmetric() -> None:
    fn = distance()
    a, b = situation("a", tracking(0)), situation("b", tracking(1))

    forward, backward = fn(a, b), fn(b, a)

    assert forward == pytest.approx(backward)


@pytest.mark.parametrize("possessing", ["Home", "Away"])
def test_observed_teams_gives_the_possessing_team_first(possessing: str) -> None:
    seq = tracking(0)
    expected = [seq.home_players, seq.away_players]
    if possessing == "Away":
        expected.reverse()

    attackers, defenders = observed_teams(seq, possessing)

    assert np.array_equal(attackers, expected[0])
    assert np.array_equal(defenders, expected[1])


def test_default_window_matches_ball_dtw() -> None:
    window = named_distance("multi_agent", {}).window

    assert window == named_distance("ball").window


def test_only_ball_weight_reduces_to_ball_only_ranking() -> None:
    # With every team group switched off, only ball features remain: same ball = 0.
    ball_only = {"centroids": 0, "compactness": 0, "extent": 0, "defensive_line": 0}
    fn = distance(weights=ball_only)

    result = fn(situation("a", tracking(0)), situation("b", tracking(1)))

    assert result == pytest.approx(0.0)


@pytest.mark.parametrize(
    "bad",
    [
        {"ball": -1.0},
        {"ball": NAN},
        dict.fromkeys(["ball", "centroids", "compactness", "extent", "defensive_line"], 0.0),
    ],
)
def test_invalid_weights_rejected(bad) -> None:
    with pytest.raises(ValueError, match="weight"):
        distance(weights=bad)


def test_unknown_situation_is_an_error() -> None:
    with pytest.raises(KeyError, match="no possessing team"):
        named_distance("multi_agent", {})(situation("a", tracking(0)), situation("b", tracking(0)))


def test_feature_definitions_on_a_known_shape() -> None:
    home = np.zeros((1, 11, 2))
    home[0, 0] = [-50, 0]  # goalkeeper
    home[0, 1:] = [[x, y] for x in (-10, 10) for y in (-20, -10, 0, 10, 20)]
    away = np.zeros((1, 11, 2))
    away[0, 0] = [50, 0]
    away[0, 1:] = [[x, y] for x in (20, 30) for y in (-5, -2.5, 0, 2.5, 5)]
    seq = tracking(home=home, away=away, ball=np.array([[1.0, 2.0]]))
    expected = np.mean([np.hypot(10, y) for y in (-20, -10, 0, 10, 20)])

    f = dict(zip(FEATURE_NAMES, team_shape_features(seq, "Home")[0], strict=True))

    assert (f["ball_x"], f["ball_y"]) == (1.0, 2.0)
    assert (f["att_centroid_x"], f["att_centroid_y"]) == (0.0, 0.0)  # goalkeeper excluded
    assert (f["def_centroid_x"], f["def_centroid_y"]) == (25.0, 0.0)
    assert (f["att_width"], f["att_depth"]) == (40.0, 20.0)
    assert (f["def_width"], f["def_depth"]) == (10.0, 10.0)
    assert f["def_deepest_outfield_x"] == 30.0  # deepest defending outfield player, not the keeper
    assert f["att_compactness"] == pytest.approx(expected)


def test_player_order_does_not_change_features_or_distance() -> None:
    seq = tracking(0)
    rng = np.random.default_rng(7)
    shuffled = TrackingSequence(
        seq.timestamps,
        seq.ball,
        seq.home_players[:, rng.permutation(11)],
        seq.away_players[:, rng.permutation(11)],
    )
    other = situation("o", tracking(3))
    fn = distance()

    features, shuffled_features = (
        team_shape_features(seq, "Home"),
        team_shape_features(shuffled, "Home"),
    )
    result, shuffled_result = fn(situation("a", seq), other), fn(situation("b", shuffled), other)

    np.testing.assert_allclose(features, shuffled_features)
    assert result == pytest.approx(shuffled_result)


def test_different_team_shapes_give_larger_distances() -> None:
    rng = np.random.default_rng(1)
    base = tracking(home=team(rng, -48.0, spread=15.0), away=team(rng, 48.0, spread=15.0))
    rng = np.random.default_rng(1)
    narrow = tracking(home=team(rng, -48.0, spread=15.0), away=team(rng, 48.0, spread=3.0))
    rng = np.random.default_rng(1)
    very_narrow = tracking(home=team(rng, -48.0, spread=15.0), away=team(rng, 48.0, spread=0.5))
    fn = distance()
    a, b, c = situation("a", base), situation("b", narrow), situation("c", very_narrow)

    to_narrow, to_very_narrow = fn(a, b), fn(a, c)
    ball_only = named_distance("ball")(a, c)

    assert 0 < to_narrow < to_very_narrow
    # Ball-only DTW cannot tell these apart: the ball path is identical.
    assert ball_only == 0.0


def test_possessing_team_decides_attackers_and_defenders() -> None:
    seq = tracking(0)
    names = list(FEATURE_NAMES)
    home_outfield, away_outfield = seq.home_players[:, 1:], seq.away_players[:, 1:]
    fn = named_distance("multi_agent", {("M", "h"): "Home", ("M", "w"): "Away"})

    home_ball, away_ball = team_shape_features(seq, "Home"), team_shape_features(seq, "Away")
    # The distance takes the role assignment from its possessing-team lookup.
    away_features = fn.frame_features(situation("w", seq))
    result = fn(situation("h", seq), situation("w", seq))

    np.testing.assert_allclose(
        home_ball[:, names.index("att_centroid_x")], home_outfield[..., 0].mean(axis=1)
    )
    np.testing.assert_allclose(
        home_ball[:, names.index("def_centroid_x")], away_outfield[..., 0].mean(axis=1)
    )
    # Swapped: the Away players are now treated as the attackers.
    np.testing.assert_allclose(
        away_ball[:, names.index("att_centroid_y")],
        np.delete(seq.away_players, seq.away_players[..., 0].mean(0).argmin(), axis=1)[..., 1].mean(
            axis=1
        ),
    )
    np.testing.assert_allclose(away_features, away_ball / FEATURE_SCALES)
    assert result > 0


def test_the_possessing_team_must_be_home_or_away() -> None:
    seq = tracking(0)

    with pytest.raises(ValueError, match="possessing_team"):
        team_shape_features(seq, "home")


def test_orientation_normalized_equivalents_have_equal_representations() -> None:
    first_half = tracking(0)  # Home attacks +x in period 1
    second_half = TrackingSequence(  # the same play after the teams swap ends
        first_half.timestamps,
        -first_half.ball,
        -first_half.home_players,
        -first_half.away_players,
    )
    directions = {(1, "Home"): 1, (2, "Home"): -1}

    def window(seq, period):
        possession = Possession("p", "M", period, "Home", seq)
        segment = PossessionSegment(possession, 1, N, (), "SET PIECE", "BALL OUT")
        sit = Situation(f"s{period}", "M", period, seq)
        return normalize_window(SituationWindow(sit, seq, segment, 1, N), directions)

    a, b = window(first_half, 1).situation, window(second_half, 2).situation
    fn = distance()

    np.testing.assert_allclose(fn.frame_features(a), fn.frame_features(b))
    assert fn(a, b) == pytest.approx(0.0)


def test_unused_squad_slots_are_ignored() -> None:
    seq = tracking(0)
    padded = TrackingSequence(
        seq.timestamps,
        seq.ball,
        np.concatenate([seq.home_players, np.full((N, 3, 2), NAN)], axis=1),
        seq.away_players,
    )

    features, padded_features = (
        team_shape_features(seq, "Home"),
        team_shape_features(padded, "Home"),
    )

    np.testing.assert_allclose(features, padded_features)


def test_partly_observed_player_is_rejected() -> None:
    seq = tracking(0)
    seq.home_players[5, 3] = NAN

    with pytest.raises(MissingPlayerObservationError, match="only some frames"):
        team_shape_features(seq, "Home")


def test_too_few_players_is_rejected() -> None:
    seq = tracking(0)
    seq.away_players[:, MIN_PLAYERS_PER_TEAM - 1 :] = NAN

    with pytest.raises(MissingPlayerObservationError, match="Away: 6 observed"):
        team_shape_features(seq, "Home")


def test_exactly_the_minimum_number_of_players_is_enough() -> None:
    seq = tracking(0)
    seq.away_players[:, MIN_PLAYERS_PER_TEAM:] = NAN

    features = team_shape_features(seq, "Home")

    assert np.isfinite(features).all()


def test_missing_ball_is_rejected_like_ball_dtw() -> None:
    seq = tracking(0)
    seq.ball[3] = NAN

    with pytest.raises(MissingBallObservationError):
        distance()(situation("a", seq), situation("b", tracking(1)))


def test_unequal_lengths_rejected() -> None:
    short = tracking(0)
    short = TrackingSequence(
        short.timestamps[:10], short.ball[:10], short.home_players[:10], short.away_players[:10]
    )

    with pytest.raises(ValueError, match="equal length"):
        distance()(situation("a", short), situation("b", tracking(1)))


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
def test_every_valid_real_situation_meets_completeness() -> None:
    from dataset_loaders.metrica import load_match
    from pitch_orientation import infer_attacking_directions
    from segmentation import extract_situations, segment_possessions

    match = load_match(REAL_GAMES / "Sample_Game_1")
    directions = infer_attacking_directions(match.tracking)
    windows = [
        normalize_window(w, directions)
        for w in extract_situations(segment_possessions(match)).windows
    ]

    fn = named_distance(
        "multi_agent",
        {(w.situation.match_id, w.situation.id): w.segment.possession.team_id for w in windows},
    )

    for w in windows:
        assert np.isfinite(fn.frame_features(w.situation)).all()


def test_cache_computes_each_situations_features_once_and_changes_no_distance() -> None:
    a, b = situation("a", tracking(seed=1)), situation("b", tracking(seed=2))
    cached, uncached = distance(cache=True), distance()

    first, second = cached.frame_features(a), cached.frame_features(a)
    first_uncached, second_uncached = uncached.frame_features(a), uncached.frame_features(a)

    assert first is second
    assert first_uncached is not second_uncached
    assert cached(a, b) == uncached(a, b)
    assert cached(b, a) == uncached(b, a)


def test_cache_still_requires_a_possessing_team() -> None:
    with pytest.raises(KeyError, match="no possessing team"):
        distance(cache=True).frame_features(situation("unknown", tracking()))


def test_distances_to_equals_per_pair_exactly() -> None:
    query = situation("a", tracking(seed=1))
    candidates = [situation(sid, tracking(seed=s)) for sid, s in (("b", 2), ("c", 3), ("o", 4))]

    for fn in (distance(), distance(window=0), distance(weights={"extent": 0.0})):
        expected = [fn(query, c) for c in candidates]

        distances = fn.distances_to(query, candidates)

        np.testing.assert_array_equal(distances, expected)


def test_possessing_team_looks_up_the_key() -> None:
    teams = {("m", "s1"): "Away"}

    team = possessing_team(teams, ("m", "s1"))

    assert team == "Away"


def test_possessing_team_names_an_unknown_situation() -> None:
    with pytest.raises(KeyError, match="no possessing team for situation"):
        possessing_team({}, ("m", "s1"))
