import csv
from pathlib import Path

import numpy as np
import pytest

from dataset_loaders.sources.grf import (
    BALL_ID,
    GOAL_AFTER_CROSSING_STEPS,
    METRES_PER_X_UNIT,
    METRES_PER_Y_UNIT,
    NO_OWNER,
    STEP_HZ,
    GrfGame,
    derive_events,
    list_matches,
    load_match,
    step_frame,
)
from segmentation.possessions import segment_possessions
from soccer_situation_domain.match import AWAY, HOME, EventType, MatchEvent
from soccer_situation_domain.tracking import FRAME_RATE_HZ

GRF_DIR = Path(__file__).resolve().parents[3] / "data/raw/grf_tracking_data"
real_data = pytest.mark.skipif(not GRF_DIR.is_dir(), reason="GRF games not downloaded")

HEADER = [
    "GAME_ID",
    "TIMESTEP",
    "TEAM_0_SCORE",
    "TEAM_1_SCORE",
    "PLAYER_ID",
    "TEAM_ID",
    "PLAYER_ROLE",
    "LOCATION_X",
    "LOCATION_Y",
    "LOCATION_Z",
    "VELOCITY_X",
    "VELOCITY_Y",
    "VELOCITY_Z",
    "ON_BALL",
]
HOME_KEEPER, HOME_STRIKER, AWAY_KEEPER = 0, 1, 100


def entity_row(game: int, step: int, player: int, x: float, y: float, on_ball: bool) -> list[str]:
    team = -1 if player == BALL_ID else 0 if player < AWAY_KEEPER else 1
    role = "-1" if player == BALL_ID else "goalkeeper"
    player_id = str(player) if player == BALL_ID else f"{player:03d}"
    location = [str(x), str(y), "0.1"]
    velocity = ["0", "0", "0"]
    return [
        str(game),
        str(step),
        "0",
        "0",
        player_id,
        str(team),
        role,
        *location,
        *velocity,
        str(on_ball),
    ]


def write_games(folder: Path, games: list[int], steps: int) -> Path:
    """A GRF file of ``games``, the ball moving right 0.25 units a step, the striker on it."""

    path = folder / f"gfootball_results_games_{games[0]}-{games[-1]}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for game in games:
            for step in range(steps):
                ball_x = 0.25 * step
                writer.writerow(entity_row(game, step, BALL_ID, ball_x, 0.21, False))
                writer.writerow(entity_row(game, step, HOME_KEEPER, -1.0, 0.0, False))
                writer.writerow(entity_row(game, step, HOME_STRIKER, ball_x, 0.21, True))
                writer.writerow(entity_row(game, step, AWAY_KEEPER, 1.0, -0.42, False))
    return path


def test_list_matches_names_every_game_in_every_file(tmp_path: Path) -> None:
    write_games(tmp_path, [0, 1, 2], steps=2)
    write_games(tmp_path, [3, 4, 5], steps=2)

    matches = list_matches(tmp_path)

    assert matches == ["grf-0000", "grf-0001", "grf-0002", "grf-0003", "grf-0004", "grf-0005"]


def test_a_missing_folder_has_no_matches(tmp_path: Path) -> None:
    matches = list_matches(tmp_path / "absent")

    assert matches == []


def test_load_match_converts_to_metres_at_25_hz(tmp_path: Path) -> None:
    write_games(tmp_path, [7, 8, 9], steps=3)

    match = load_match(tmp_path, "grf-0008")

    tracking = match.tracking[1]
    frames = step_frame(2) + 1
    assert match.match_id == "grf-0008"
    assert list(match.tracking) == [1]
    np.testing.assert_array_equal(match.frames[1], np.arange(frames))
    np.testing.assert_allclose(tracking.timestamps, np.arange(frames) / FRAME_RATE_HZ)
    assert tracking.home_players.shape == (frames, 2, 2)
    assert tracking.away_players.shape == (frames, 1, 2)
    np.testing.assert_allclose(
        tracking.ball[step_frame(2)], [0.5 * METRES_PER_X_UNIT, -0.21 * METRES_PER_Y_UNIT]
    )
    np.testing.assert_allclose(tracking.away_players[0, 0], [52.5, 34.0])


def test_positions_between_steps_are_interpolated(tmp_path: Path) -> None:
    write_games(tmp_path, [0], steps=3)  # the ball moves 0.25 units per 0.1 s step

    ball = load_match(tmp_path, "grf-0000").tracking[1].ball

    units_per_frame = 0.25 * STEP_HZ / FRAME_RATE_HZ
    expected = np.arange(len(ball)) * units_per_frame * METRES_PER_X_UNIT
    np.testing.assert_allclose(ball[:, 0], expected)


def test_an_unknown_game_is_an_error(tmp_path: Path) -> None:
    write_games(tmp_path, [0], steps=2)

    with pytest.raises(FileNotFoundError, match="GRF game 5"):
        load_match(tmp_path, "grf-0005")


def test_a_match_id_from_another_dataset_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a GRF match ID"):
        load_match(tmp_path, "Sample_Game_1")


def game_from_owners(
    owners: list[tuple[int, int]], ball_x: list[float], goals: list[tuple[int, int]]
) -> GrfGame:
    """A game whose step ``s`` has the owner ``owners[s]`` (team, player) and the ball at
    ``ball_x[s]``; each ``(step, team)`` in ``goals`` adds a goal for that team."""

    steps = len(owners)
    positions = np.zeros((steps, 4, 2))
    positions[:, 0, 0] = ball_x
    score = np.zeros((steps, 2), dtype=np.int64)
    for step, team in goals:
        score[step:, team] += 1
    return GrfGame(
        positions=positions,
        owner_team=np.array([team for team, _ in owners], dtype=np.int64),
        owner_player=np.array([player for _, player in owners], dtype=np.int64),
        score=score,
        n_home=2,
        n_away=1,
    )


NOBODY = (NO_OWNER, NO_OWNER)
KEEPER, STRIKER, OPPONENT = (0, HOME_KEEPER), (0, HOME_STRIKER), (1, AWAY_KEEPER)


def event(team: str, kind: EventType, start_step: int, end_step: int | None = None) -> MatchEvent:
    end = None if end_step is None else step_frame(end_step)
    return MatchEvent(team, kind, 1, step_frame(start_step), end)


def test_events_follow_the_ball_owner() -> None:
    owners = [KEEPER, KEEPER, NOBODY, STRIKER, STRIKER, OPPONENT, OPPONENT, NOBODY]
    owners += [NOBODY] * GOAL_AFTER_CROSSING_STEPS  # the restart is taken after a while
    restart = len(owners)
    owners += [KEEPER, NOBODY, NOBODY, OPPONENT]
    ball_x = [0.0] * len(owners)
    ball_x[7] = 1.1  # the opponent puts the ball out
    game = game_from_owners(owners, ball_x, goals=[(restart + 2, 0)])

    events = derive_events(game)

    assert events == (
        event(HOME, EventType.SET_PIECE, 0),
        event(HOME, EventType.PASS, 1, 3),
        event(HOME, EventType.BALL_LOST, 4),
        event(AWAY, EventType.RECOVERY, 5),
        event(AWAY, EventType.BALL_OUT, 7),
        event(HOME, EventType.SET_PIECE, restart),
        event(HOME, EventType.SHOT, restart, restart + 2),
        event(AWAY, EventType.SET_PIECE, restart + 3),
    )


def test_the_ball_crossing_into_the_goal_is_a_goal_not_a_ball_out() -> None:
    owners = [STRIKER, NOBODY, NOBODY, NOBODY]
    ball_x = [0.9, 1.0, 1.05, 0.0]

    events = derive_events(game_from_owners(owners, ball_x, goals=[(3, 0)]))

    assert [e.type for e in events] == [EventType.SET_PIECE, EventType.SHOT]


def test_a_loaded_game_has_one_possession_while_the_striker_keeps_the_ball(
    tmp_path: Path,
) -> None:
    write_games(tmp_path, [0], steps=4)
    match = load_match(tmp_path, "grf-0000")

    possessions = segment_possessions(match)

    assert match.events == (event(HOME, EventType.SET_PIECE, 0),)
    assert [(p.possession.team_id, p.start_reason, p.end_reason) for p in possessions] == [
        (HOME, "SET PIECE", "period_end")
    ]


@real_data
def test_a_real_game_loads_as_eleven_a_side_for_five_minutes() -> None:
    match = load_match(GRF_DIR, "grf-0000")

    tracking = match.tracking[1]
    shots = [e for e in match.events if e.type == EventType.SHOT]
    assert len(list_matches(GRF_DIR)) == 3000
    assert tracking.home_players.shape == (7501, 11, 2)
    assert tracking.away_players.shape == (7501, 11, 2)
    assert not np.isnan(tracking.ball).any()
    assert len(shots) == 3  # the game ends 2-1
    assert np.abs(tracking.ball[:, 0]).max() < 60
