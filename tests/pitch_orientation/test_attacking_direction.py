from pathlib import Path

import numpy as np
import pytest
from numpy.typing import ArrayLike

from distance_similarity_functions.ball_dtw import BallDTWDistance
from pitch_orientation.attacking_direction import (
    AmbiguousAttackingDirectionError,
    infer_attacking_directions,
    infer_period_directions,
    normalize_window,
    orient_tracking,
)
from segmentation.possessions import PossessionSegment
from segmentation.situations import SituationWindow
from soccer_situation_domain.situation import Possession, Situation
from soccer_situation_domain.tracking import TrackingSequence

NAN = float("nan")
REAL_GAMES = Path(__file__).resolve().parents[2] / "data/raw/metrica/data"


def team(keeper_x: float, outfield_x: float = 0.0, n: int = 5) -> np.ndarray:
    """(n frames, 3 players, 2): a goalkeeper at keeper_x and two outfield players."""
    frame = np.array([[keeper_x, 0.0], [outfield_x, 10.0], [outfield_x, -10.0]])
    return np.repeat(frame[None], n, axis=0)


def make_tracking(ball: ArrayLike, home: np.ndarray, away: np.ndarray) -> TrackingSequence:
    ball_xy = np.asarray(ball, dtype=np.float64)
    timestamps = np.asarray(np.arange(len(ball_xy)) * 0.04, dtype=np.float64)
    return TrackingSequence(timestamps, ball_xy, home, away)


def window(
    tracking: TrackingSequence, period: int, team_id: str, future: TrackingSequence
) -> SituationWindow:
    possession = Possession("pos", "M", period, team_id, tracking)
    segment = PossessionSegment(
        possession, 1, len(tracking.timestamps), (), "SET PIECE", "BALL OUT"
    )
    return SituationWindow(Situation("s", "M", period, tracking), future, segment, 1, 1)


@pytest.mark.parametrize(
    ("home_keeper_x", "away_keeper_x", "expected"),
    [(-45.0, 44.0, {"Home": 1, "Away": -1}), (46.0, -43.0, {"Home": -1, "Away": 1})],
)
def test_team_attacks_away_from_its_goalkeeper(
    home_keeper_x: float, away_keeper_x: float, expected: dict[str, int]
) -> None:
    tracking = make_tracking(np.zeros((5, 2)), team(home_keeper_x, -5), team(away_keeper_x, 5))

    directions = infer_period_directions(tracking)

    assert directions == expected


def test_inference_ignores_unused_squad_slots() -> None:
    home = np.concatenate([team(-45.0), np.full((5, 2, 2), NAN)], axis=1)  # substitutes never on
    tracking = make_tracking(np.zeros((5, 2)), home, team(45.0))

    directions = infer_period_directions(tracking)

    assert directions == {"Home": 1, "Away": -1}


def _substitute(x: float, on_from: int, n: int = 20) -> np.ndarray:
    """(n frames, 1 player, 2): a player at x who is only on the pitch from frame on_from."""
    player = np.full((n, 1, 2), NAN)
    player[on_from:] = (x, 0.0)
    return player


def test_brief_substitute_deep_in_the_opponents_box_is_not_the_keeper() -> None:
    # Home keeper at +45 (home attacks -x); a home sub on for the last 3 of 20 frames
    # stands at -48, further from the centre line than the real keeper.
    home = np.concatenate([team(45.0, n=20), _substitute(-48.0, on_from=17)], axis=1)
    tracking = make_tracking(np.zeros((20, 2)), home, team(-45.0, n=20))

    directions = infer_period_directions(tracking)

    assert directions == {"Home": -1, "Away": 1}


def test_goalkeeper_substitution_still_finds_a_keeper() -> None:
    # The keeper is replaced after 8 of 20 frames: the replacement was on for 60%.
    first = np.full((20, 1, 2), NAN)
    first[:8] = (-45.0, 0.0)
    home = np.concatenate([team(-5.0, n=20)[:, 1:], first, _substitute(-44.0, on_from=8)], axis=1)
    tracking = make_tracking(np.zeros((20, 2)), home, team(45.0, n=20))

    directions = infer_period_directions(tracking)

    assert directions == {"Home": 1, "Away": -1}


def test_one_sided_game_striker_deeper_than_a_high_keeper() -> None:
    # Home keeper plays high at +29 m (home attacks -x) while its striker camps at -30 m,
    # further from the centre line. The away keeper at -46.7 m is unmistakable.
    home = np.repeat(np.array([[[29.0, 0.0], [-30.0, 5.0], [-10.0, -5.0]]]), 5, axis=0)
    tracking = make_tracking(np.zeros((5, 2)), home, team(-46.7, outfield_x=-30.0))

    directions = infer_period_directions(tracking)

    assert directions == {"Home": -1, "Away": 1}


def test_contradiction_without_a_clear_keeper_is_still_ambiguous() -> None:
    home = np.repeat(np.array([[[29.0, 0.0], [-30.0, 5.0]]]), 5, axis=0)
    away = np.repeat(np.array([[[-31.0, 0.0], [5.0, 5.0]]]), 5, axis=0)  # neither keeper is clear

    with pytest.raises(AmbiguousAttackingDirectionError, match="both teams"):
        infer_period_directions(make_tracking(np.zeros((5, 2)), home, away))


def test_both_keepers_same_end_is_ambiguous() -> None:
    with pytest.raises(AmbiguousAttackingDirectionError, match="both teams"):
        infer_period_directions(make_tracking(np.zeros((5, 2)), team(-45.0), team(-40.0)))


def test_keeper_near_centre_is_ambiguous() -> None:
    with pytest.raises(AmbiguousAttackingDirectionError, match="centre line"):
        infer_period_directions(make_tracking(np.zeros((5, 2)), team(-10.0), team(45.0)))


def test_directions_cover_every_period_and_team() -> None:
    tracking = {
        1: make_tracking(np.zeros((5, 2)), team(-45.0), team(45.0)),
        2: make_tracking(np.zeros((5, 2)), team(45.0), team(-45.0)),  # ends swapped at half-time
    }

    directions = infer_attacking_directions(tracking)

    assert directions == {
        (1, "Home"): 1,
        (1, "Away"): -1,
        (2, "Home"): -1,
        (2, "Away"): 1,
    }


def test_negative_direction_rotates_180_degrees() -> None:
    original = make_tracking([[10.0, 5.0], [20.0, -3.0]], team(-45.0, n=2), team(30.0, n=2))

    rotated = orient_tracking(original, -1)

    np.testing.assert_array_equal(rotated.ball, [[-10.0, -5.0], [-20.0, 3.0]])
    np.testing.assert_array_equal(rotated.home_players, -original.home_players)
    np.testing.assert_array_equal(rotated.away_players, -original.away_players)
    np.testing.assert_array_equal(rotated.timestamps, original.timestamps)


def test_rotation_preserves_flanks_and_is_its_own_inverse() -> None:
    # A player on the attacking team's right flank stays on its right after rotation.
    original = make_tracking([[-30.0, -20.0]], team(-45.0, n=1), team(45.0, n=1))

    rotated = orient_tracking(original, -1)
    twice = orient_tracking(rotated, -1)

    assert rotated.ball[0].tolist() == [30.0, 20.0]
    np.testing.assert_array_equal(twice.ball, original.ball)


def test_positive_direction_is_identity_copy() -> None:
    original = make_tracking([[1.0, 2.0]], team(-45.0, n=1), team(45.0, n=1))

    same = orient_tracking(original, 1)

    np.testing.assert_array_equal(same.ball, original.ball)
    assert same.ball is not original.ball


def test_source_arrays_are_never_modified_or_shared() -> None:
    original = make_tracking([[1.0, 2.0], [3.0, 4.0]], team(-45.0, n=2), team(45.0, n=2))
    snapshot = [a.copy() for a in (original.ball, original.home_players, original.away_players)]

    rotated = orient_tracking(original, -1)

    for before, after in zip(
        snapshot, (original.ball, original.home_players, original.away_players), strict=True
    ):
        np.testing.assert_array_equal(before, after)
    assert not np.shares_memory(rotated.ball, original.ball)
    assert not np.shares_memory(rotated.home_players, original.home_players)


def test_missing_values_stay_missing() -> None:
    home = team(-45.0, n=2)
    home[1, 1] = NAN

    rotated = orient_tracking(make_tracking([[NAN, NAN], [5.0, 5.0]], home, team(45.0, n=2)), -1)

    assert np.isnan(rotated.ball[0]).all()
    assert np.isnan(rotated.home_players[1, 1]).all()
    assert rotated.ball[1].tolist() == [-5.0, -5.0]


def test_ball_height_is_not_rotated() -> None:
    rotated = orient_tracking(
        make_tracking([[1.0, 2.0, 0.5]], team(-45.0, n=1), team(45.0, n=1)), -1
    )

    assert rotated.ball[0].tolist() == [-1.0, -2.0, 0.5]


@pytest.mark.parametrize("bad", [0, 2, -2, 0.5])
def test_invalid_direction_is_rejected(bad: int) -> None:  # 0.5 is deliberately invalid
    with pytest.raises(ValueError, match="direction"):
        orient_tracking(make_tracking([[0.0, 0.0]], team(-45.0, n=1), team(45.0, n=1)), bad)


@pytest.mark.parametrize(
    ("period", "team_id"), [(1, "Home"), (1, "Away"), (2, "Home"), (2, "Away")]
)
def test_possessing_team_always_ends_up_attacking_positive_x(period: int, team_id: str) -> None:
    directions = {(1, "Home"): 1, (1, "Away"): -1, (2, "Home"): -1, (2, "Away"): 1}
    direction = directions[(period, team_id)]
    attack = np.column_stack([np.linspace(0, 30, 10) * direction, np.zeros(10)])  # toward its goal
    tracking = make_tracking(attack, team(-45.0 * direction, n=10), team(45.0 * direction, n=10))

    oriented = normalize_window(window(tracking, period, team_id, tracking), directions)

    assert oriented.situation.tracking.ball[-1, 0] > oriented.situation.tracking.ball[0, 0]
    assert oriented.continuation.ball[-1, 0] > 0


def test_mirrored_equivalent_situations_normalize_identically() -> None:
    rng = np.random.default_rng(0)
    frames = 125
    ball = np.cumsum(rng.normal(size=(frames, 2)), axis=0)
    home, away = rng.normal(size=(frames, 11, 2)) * 20, rng.normal(size=(frames, 11, 2)) * 20
    first_half = make_tracking(ball, home, away)  # Home attacks +x in period 1
    second_half = make_tracking(-ball, -home, -away)  # same play after swapping ends
    directions = {(1, "Home"): 1, (2, "Home"): -1}

    oriented_first = normalize_window(window(first_half, 1, "Home", first_half), directions)
    oriented_second = normalize_window(window(second_half, 2, "Home", second_half), directions)
    normalized = BallDTWDistance()(oriented_first.situation, oriented_second.situation)
    raw = BallDTWDistance()(
        window(first_half, 1, "Home", first_half).situation,
        window(second_half, 2, "Home", second_half).situation,
    )

    for from_first_half, from_second_half in [
        (oriented_first.situation.tracking.ball, oriented_second.situation.tracking.ball),
        (
            oriented_first.situation.tracking.home_players,
            oriented_second.situation.tracking.home_players,
        ),
        (
            oriented_first.situation.tracking.away_players,
            oriented_second.situation.tracking.away_players,
        ),
        (oriented_first.continuation.ball, oriented_second.continuation.ball),
    ]:
        np.testing.assert_allclose(from_first_half, from_second_half)
    assert normalized == pytest.approx(0.0)
    assert raw > 1  # without normalisation the same play looks different


def test_normalize_window_keeps_raw_segment_and_metadata() -> None:
    tracking = make_tracking([[10.0, 0.0]], team(45.0, n=1), team(-45.0, n=1))
    raw_window = window(tracking, 1, "Home", tracking)

    oriented = normalize_window(raw_window, {(1, "Home"): -1})

    assert oriented.segment is raw_window.segment
    assert oriented.situation.id == raw_window.situation.id and oriented.situation.period == 1
    assert raw_window.situation.tracking.ball[0, 0] == 10.0  # original untouched
    assert oriented.situation.tracking.ball[0, 0] == -10.0


def test_missing_direction_is_an_error() -> None:
    tracking = make_tracking([[0.0, 0.0]], team(-45.0, n=1), team(45.0, n=1))

    with pytest.raises(KeyError, match="period 2"):
        normalize_window(window(tracking, 2, "Away", tracking), {(1, "Away"): 1})


@pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")
@pytest.mark.parametrize(
    ("game", "expected"),
    [
        ("Sample_Game_1", {(1, "Home"): 1, (1, "Away"): -1, (2, "Home"): -1, (2, "Away"): 1}),
        ("Sample_Game_2", {(1, "Home"): -1, (1, "Away"): 1, (2, "Home"): 1, (2, "Away"): -1}),
    ],
)
def test_real_directions_match_goalkeepers(game: str, expected: dict[tuple[int, str], int]) -> None:
    from dataset_loaders.sources.metrica import load_match

    match = load_match(REAL_GAMES / game)

    directions = infer_attacking_directions(match.tracking)

    assert directions == expected
