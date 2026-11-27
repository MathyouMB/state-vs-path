from pathlib import Path

import numpy as np
import pytest

from dataset_loaders.metrica import load_match, to_metres
from soccer_situation_domain.tracking import FRAME_SECONDS

NAN = float("nan")
REAL_GAME = Path(__file__).resolve().parents[2] / "data/raw/metrica/data/Sample_Game_1"


# --- synthetic game builder ------------------------------------------------------


def _fmt(value: float) -> str:
    return "NaN" if np.isnan(value) else repr(value)


def _write_team(path: Path, team: str, players: dict[str, list], ball: list, periods: list) -> None:
    """players: {"Player1": [(x, y) per frame]}, ball: [(x, y) per frame], periods: [p per frame]."""
    ids = list(players)
    team_row = ["", "", ""] + [x for _ in ids for x in (team, "")] + ["", ""]
    jersey_row = (
        ["", "", ""] + [x for pid in ids for x in (pid.removeprefix("Player"), "")] + ["", ""]
    )
    name_row = (
        ["Period", "Frame", "Time [s]"] + [x for pid in ids for x in (pid, "")] + ["Ball", ""]
    )
    lines = [",".join(team_row), ",".join(jersey_row), ",".join(name_row)]
    for i, period in enumerate(periods):
        frame = i + 1
        values = [str(period), str(frame), repr(round(frame * FRAME_SECONDS, 2))]
        for pid in ids:
            values += [_fmt(players[pid][i][0]), _fmt(players[pid][i][1])]
        values += [_fmt(ball[i][0]), _fmt(ball[i][1])]
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n")


EVENT_HEADER = "Team,Type,Subtype,Period,Start Frame,Start Time [s],End Frame,End Time [s],From,To,Start X,Start Y,End X,End Y"


def make_game(
    root: Path,
    *,
    home: dict | None = None,
    away: dict | None = None,
    ball: list | None = None,
    periods: list | None = None,
    away_ball: list | None = None,
    events: list[str] | None = None,
    name: str = "Sample_Game_9",
) -> Path:
    periods = periods or [1, 1, 2, 2]
    n = len(periods)
    home = home or {"Player1": [(0.5, 0.5)] * n, "Player2": [(0.25, 0.75)] * n}
    away = away or {"Player15": [(0.75, 0.25)] * n}
    ball = ball or [(0.5, 0.5)] * n
    game = root / name
    game.mkdir()
    _write_team(game / f"{name}_RawTrackingData_Home_Team.csv", "Home", home, ball, periods)
    _write_team(
        game / f"{name}_RawTrackingData_Away_Team.csv", "Away", away, away_ball or ball, periods
    )
    rows = (
        events
        if events is not None
        else ["Home,PASS,,1,1,0.04,2,0.08,Player1,Player2,0.5,0.5,0.25,0.75"]
    )
    (game / f"{name}_RawEventsData.csv").write_text("\n".join([EVENT_HEADER, *rows]) + "\n")
    return game


# --- coordinates -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("normalised", "metres"),
    [
        ((0.5, 0.5), (0.0, 0.0)),  # kick-off spot is the origin
        ((0.0, 0.0), (-52.5, 34.0)),  # top-left corner: y points up
        ((1.0, 1.0), (52.5, -34.0)),  # bottom-right corner
        ((1.0, 0.5), (52.5, 0.0)),  # centre of right goal line
    ],
)
def test_to_metres_maps_normalised_pitch_to_centre_origin(
    normalised: tuple[float, float], metres: tuple[float, float]
) -> None:
    np.testing.assert_allclose(to_metres(np.array(normalised)), metres)


def test_to_metres_keeps_nan_and_off_pitch_values() -> None:
    out = to_metres(np.array([[NAN, NAN], [1.05, -0.05]]))
    assert np.isnan(out[0]).all()
    np.testing.assert_allclose(out[1], [57.75, 37.4])


def test_loaded_positions_are_in_metres(tmp_path: Path) -> None:
    match = load_match(make_game(tmp_path))
    first = match.tracking[1]
    np.testing.assert_allclose(first.home_players[0, 0], [0.0, 0.0])
    np.testing.assert_allclose(first.home_players[0, 1], [-26.25, -17.0])
    np.testing.assert_allclose(first.away_players[0, 0], [26.25, 17.0])
    np.testing.assert_allclose(first.ball[0], [0.0, 0.0])


# --- shapes, periods, timestamps --------------------------------------------------


def test_splits_by_period_with_expected_shapes(tmp_path: Path) -> None:
    match = load_match(make_game(tmp_path, periods=[1, 1, 1, 2, 2]))
    assert sorted(match.tracking) == [1, 2]
    first, second = match.tracking[1], match.tracking[2]
    assert first.timestamps.shape == (3,)
    assert first.ball.shape == (3, 2)
    assert first.home_players.shape == (3, 2, 2)
    assert first.away_players.shape == (3, 1, 2)
    assert second.home_players.shape == (2, 2, 2)


def test_teams_can_have_different_squad_sizes(tmp_path: Path) -> None:
    away = {f"Player{i}": [(0.6, 0.6)] * 4 for i in (15, 16, 17)}
    match = load_match(make_game(tmp_path, away=away))
    assert match.home_player_ids == ("Player1", "Player2")
    assert match.away_player_ids == ("Player15", "Player16", "Player17")
    assert match.tracking[1].away_players.shape == (2, 3, 2)


def test_timestamps_and_frames_are_preserved(tmp_path: Path) -> None:
    match = load_match(make_game(tmp_path, periods=[1, 1, 2, 2]))
    np.testing.assert_allclose(match.tracking[1].timestamps, [0.04, 0.08])
    np.testing.assert_allclose(match.tracking[2].timestamps, [0.12, 0.16])  # match clock, no reset
    np.testing.assert_array_equal(match.frames[1], [1, 2])
    np.testing.assert_array_equal(match.frames[2], [3, 4])


def test_player_axis_follows_player_id_order(tmp_path: Path) -> None:
    home = {"Player7": [(0.0, 0.5)] * 4, "Player3": [(1.0, 0.5)] * 4}
    events = ["Home,PASS,,1,1,0.04,2,0.08,Player7,Player3,0.5,0.5,0.5,0.5"]
    match = load_match(make_game(tmp_path, home=home, events=events))
    assert match.home_player_ids == ("Player7", "Player3")
    assert match.tracking[1].home_players[0, 0, 0] == pytest.approx(-52.5)
    assert match.tracking[1].home_players[0, 1, 0] == pytest.approx(52.5)


# --- missing observations ----------------------------------------------------------


def test_missing_observations_stay_nan(tmp_path: Path) -> None:
    home = {
        "Player1": [(0.5, 0.5), (NAN, NAN), (0.5, 0.5), (0.5, 0.5)],
        "Player2": [(0.25, 0.75)] * 4,
    }
    ball = [(0.5, 0.5), (0.5, 0.5), (NAN, NAN), (0.5, 0.5)]
    match = load_match(make_game(tmp_path, home=home, ball=ball))
    assert np.isnan(match.tracking[1].home_players[1, 0]).all()
    assert np.isnan(match.tracking[2].ball[0]).all()
    assert not np.isnan(match.tracking[1].home_players[0, 0]).any()


def test_rejects_x_without_y(tmp_path: Path) -> None:
    ball = [(0.5, NAN), (0.5, 0.5), (0.5, 0.5), (0.5, 0.5)]
    with pytest.raises(ValueError, match="missing together"):
        load_match(make_game(tmp_path, ball=ball))


# --- synchronisation validation ----------------------------------------------------


def test_rejects_ball_disagreement_between_files(tmp_path: Path) -> None:
    away_ball = [(0.5, 0.5), (0.9, 0.9), (0.5, 0.5), (0.5, 0.5)]
    with pytest.raises(ValueError, match="ball"):
        load_match(make_game(tmp_path, away_ball=away_ball))


def test_rejects_different_frame_counts(tmp_path: Path) -> None:
    game = make_game(tmp_path)
    away = game / "Sample_Game_9_RawTrackingData_Away_Team.csv"
    away.write_text("".join(away.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(ValueError, match="frames"):
        load_match(game)


def test_rejects_swapped_team_files(tmp_path: Path) -> None:
    game = make_game(tmp_path)
    home = game / "Sample_Game_9_RawTrackingData_Home_Team.csv"
    home.write_text(home.read_text().replace("Home", "Away"))
    with pytest.raises(ValueError, match="team label"):
        load_match(game)


def test_unsupported_format_gives_clear_error(tmp_path: Path) -> None:
    (tmp_path / "Sample_Game_3").mkdir()
    with pytest.raises(FileNotFoundError, match="EPTS"):
        load_match(tmp_path / "Sample_Game_3")


# --- events -------------------------------------------------------------------------


def test_events_keep_raw_labels_and_convert_coordinates(tmp_path: Path) -> None:
    match = load_match(make_game(tmp_path))
    (event,) = match.events
    assert (event.team, event.type.value, event.subtype, event.period) == ("Home", "PASS", None, 1)
    assert (event.start_frame, event.end_frame) == (1, 2)
    assert (event.from_player, event.to_player) == ("Player1", "Player2")
    assert (event.start_x, event.start_y) == pytest.approx((0.0, 0.0))
    assert (event.end_x, event.end_y) == pytest.approx((-26.25, -17.0))


def test_instantaneous_event_without_location(tmp_path: Path) -> None:
    events = ["Away,SET PIECE,KICK OFF,1,1,0.04,0,0,Player15,,NaN,NaN,NaN,NaN"]
    (event,) = load_match(make_game(tmp_path, events=events)).events
    assert event.subtype == "KICK OFF"
    assert event.end_frame is None and event.end_time is None
    assert event.to_player is None
    assert np.isnan([event.start_x, event.start_y, event.end_x, event.end_y]).all()


def test_rejects_events_for_unknown_players(tmp_path: Path) -> None:
    events = ["Home,PASS,,1,1,0.04,2,0.08,Player1,Player99,0.5,0.5,0.5,0.5"]
    with pytest.raises(ValueError, match="Player99"):
        load_match(make_game(tmp_path, events=events))


# --- in-memory cache ------------------------------------------------------------------


def test_rejects_unknown_event_type(tmp_path: Path) -> None:
    game = make_game(tmp_path)
    events = game / "Sample_Game_9_RawEventsData.csv"
    events.write_text(events.read_text().replace("PASS", "DRIBBLE"))
    with pytest.raises(ValueError, match="unknown Metrica event type 'DRIBBLE'"):
        load_match(game)


def test_repeated_load_returns_the_cached_match(tmp_path: Path) -> None:
    game = make_game(tmp_path)
    assert load_match(game) is load_match(game)
    assert load_match(game) is load_match(tmp_path / "." / game.name)  # same directory


def test_cached_arrays_are_read_only(tmp_path: Path) -> None:
    match = load_match(make_game(tmp_path))
    seq = match.tracking[1]
    for array in (seq.timestamps, seq.ball, seq.home_players, seq.away_players, match.frames[1]):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_changed_file_is_reloaded(tmp_path: Path) -> None:
    game = make_game(tmp_path)
    first = load_match(game)
    events = game / "Sample_Game_9_RawEventsData.csv"
    events.write_text(events.read_text().replace("PASS", "SHOT"))
    second = load_match(game)
    assert second is not first
    assert second.events[0].type.value == "SHOT"


# --- real data ----------------------------------------------------------------------


@pytest.mark.skipif(not REAL_GAME.is_dir(), reason="Metrica raw data not downloaded")
def test_real_first_frame_keeps_metricas_documented_orientation() -> None:
    """Raw frame 1 has the ball at (0.45472, 0.38709): above halfway (y < 0.5, y points down).

    kloppy's CSV reader stores 1 - y; the loader must undo that, or every y is mirrored.
    """
    match = load_match(REAL_GAME)
    np.testing.assert_allclose(
        match.tracking[1].ball[0], [(0.45472 - 0.5) * 105, (0.5 - 0.38709) * 68], atol=1e-9
    )
    np.testing.assert_allclose(
        match.tracking[1].home_players[0, 0], [(0.00082 - 0.5) * 105, (0.5 - 0.48238) * 68]
    )


@pytest.mark.skipif(not REAL_GAME.is_dir(), reason="Metrica raw data not downloaded")
def test_loads_real_sample_game_1() -> None:
    match = load_match(REAL_GAME)
    assert len(match.home_player_ids) == len(match.away_player_ids) == 14
    assert sorted(match.tracking) == [1, 2]
    total = sum(len(t.timestamps) for t in match.tracking.values())
    assert total == 145_006
    assert match.frames[2][0] == match.frames[1][-1] + 1
    for seq in match.tracking.values():
        assert np.nanmax(np.abs(seq.home_players[..., 0])) < 60  # within ~105 m pitch + margin
        assert np.nanmax(np.abs(seq.home_players[..., 1])) < 40  # within ~68 m pitch + margin
        assert np.isnan(seq.ball).any()  # ball gaps are kept, not zero-filled
    assert match.events[0].type.value == "SET PIECE"
