"""Load Metrica Sports sample games (legacy CSV format) into the shared domain types.

Supports Sample_Game_1 and Sample_Game_2. Sample_Game_3 uses the FIFA EPTS
format and is not supported here.

Raw Metrica layout (per game directory):
    Sample_Game_N_RawTrackingData_Home_Team.csv
    Sample_Game_N_RawTrackingData_Away_Team.csv
    Sample_Game_N_RawEventsData.csv

Each tracking CSV has three header rows (team label, jersey number, column
name), then one row per frame: Period, Frame, Time [s], then an x,y pair per
player, then a Ball x,y pair. Both files carry the same frames and ball.

Parsing
-------
Tracking is parsed by kloppy (``kloppy.metrica.load_tracking_csv``). kloppy has
no reader for the legacy CSV *event* files, so events are still parsed here.

kloppy does not check everything this loader guarantees, so a cheap pass over
the raw files runs first: team labels, header layout, equal frame counts, and
x/y missing together. kloppy itself rejects files that disagree on frame
numbers or ball position.

Coordinates
-----------
Metrica's README defines the normalised pitch: "(0,0) is the top left, (1,1) is
the bottom right", so raw y points down. kloppy's legacy-CSV reader stores
``1 - y`` instead, which mirrors the pitch top to bottom. This loader undoes
that flip, so positions follow Metrica's documented convention, and converts to
centre-origin metres with y pointing up:
    x_m = (x - 0.5) * 105
    y_m = (0.5 - y) * 68
Attacking direction is left as recorded (teams swap ends at half-time).

Timestamps are on the match clock (they do not reset at half-time):
frame * 0.04 s, which equals the files' Time [s] column.

Events
------
Metrica's nine event types are the shared ``EventType`` vocabulary, so each row maps
onto one directly; an unknown type is an error. An End Frame of 0 (an instantaneous
event, such as a kick-off) becomes None.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
from kloppy import metrica as kloppy_metrica
from kloppy.domain import Frame, Player
from numpy.typing import NDArray

from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M
from soccer_situation_domain.tracking import FRAME_RATE_HZ, TrackingSequence

from .match_cache import MatchCache

_HEADER_ROWS = 3
_LEADING_COLUMNS = 3  # Period, Frame, Time [s]


def to_metres_x(x: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
    return (x - 0.5) * PITCH_LENGTH_M


def to_metres_y(y: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
    return (0.5 - y) * PITCH_WIDTH_M


def to_metres(xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert an array whose last axis is (x, y) from Metrica units to metres."""

    out = np.empty_like(xy, dtype=np.float64)
    out[..., 0] = to_metres_x(xy[..., 0])
    out[..., 1] = to_metres_y(xy[..., 1])
    return out


# The raw-file checks below cover what kloppy does not verify.
def _read_header(path: Path, expected_team: str) -> tuple[str, ...]:
    """Check one tracking file's header rows; return its player IDs in column order."""

    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        team_row, _jersey_row, name_row = (next(reader) for _ in range(_HEADER_ROWS))

    teams = {label for label in team_row[_LEADING_COLUMNS:] if label}
    if teams != {expected_team}:
        raise ValueError(f"{path.name}: expected team label {expected_team!r}, found {teams}")
    if name_row[-2:] != ["Ball", ""]:
        raise ValueError(f"{path.name}: expected final Ball x,y columns, found {name_row[-2:]}")

    player_names = name_row[_LEADING_COLUMNS:-2]
    if len(player_names) % 2 or any(player_names[1::2]):
        raise ValueError(f"{path.name}: player columns are not x,y pairs")
    return tuple(player_names[0::2])


def _data_rows(path: Path) -> Iterator[list[str]]:
    with path.open(newline="") as handle:
        yield from itertools.islice(csv.reader(handle), _HEADER_ROWS, None)


def _check_rows(home_path: Path, away_path: Path) -> None:
    """Equal frame counts, and every x,y pair (players and ball) missing together."""

    home_rows = away_rows = 0
    for home, away in itertools.zip_longest(_data_rows(home_path), _data_rows(away_path)):
        for name, row in (("home", home), ("away", away)):
            if row is None:
                continue
            values = row[_LEADING_COLUMNS:]
            for x, y in zip(values[0::2], values[1::2], strict=True):
                if math.isnan(float(x)) != math.isnan(float(y)):
                    raise ValueError(f"{name} frame {row[1]}: x and y are not missing together")
        home_rows += home is not None
        away_rows += away is not None
    if home_rows != away_rows:
        raise ValueError(f"home has {home_rows} frames, away has {away_rows}")


# kloppy parses the tracking; this checks and reshapes its output.
def _load_tracking(
    home_path: Path, away_path: Path, n_home: int, n_away: int
) -> tuple[dict[int, TrackingSequence], dict[int, NDArray[np.int64]]]:
    with home_path.open("rb") as home_file, away_path.open("rb") as away_file:
        dataset = kloppy_metrica.load_tracking_csv(
            home_data=home_file, away_data=away_file, coordinates="metrica"
        )

    teams = {str(team.ground): team for team in dataset.metadata.teams}
    # kloppy keeps each team's players in file column order, the same order as our IDs.
    slot = {
        player: (side, index)
        for side, team in teams.items()
        for index, player in enumerate(team.players)
    }
    if (len(teams["home"].players), len(teams["away"].players)) != (n_home, n_away):
        raise ValueError("kloppy and the file headers disagree on squad sizes")

    frame_ids, periods, ball, players = _read_frames(dataset.frames, slot, n_home, n_away)
    if np.any(np.diff(frame_ids) != 1):
        raise ValueError("frames are not contiguous")

    # Undo kloppy's y flip (see module docstring): back to Metrica's raw convention.
    for xy in (ball, players["home"], players["away"]):
        xy[..., 1] = 1.0 - xy[..., 1]

    return _split_periods(frame_ids, periods, ball, players)


def _read_frames(
    frames: Sequence[Frame], slot: Mapping[Player, tuple[str, int]], n_home: int, n_away: int
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], dict[str, NDArray[np.float64]]
]:
    """Each frame's ID and period, and the ball and each side's players at it as kloppy
    gives them, NaN where missing."""

    n = len(frames)
    frame_ids = np.empty(n, dtype=np.int64)
    periods = np.empty(n, dtype=np.int64)
    ball = np.full((n, 2), np.nan)
    players = {"home": np.full((n, n_home, 2), np.nan), "away": np.full((n, n_away, 2), np.nan)}
    for row, frame in enumerate(frames):
        frame_ids[row] = frame.frame_id
        periods[row] = frame.period.id
        if frame.ball_coordinates is not None:
            ball[row] = frame.ball_coordinates.x, frame.ball_coordinates.y
        for player, data in frame.players_data.items():
            side, index = slot[player]
            players[side][row, index] = data.coordinates.x, data.coordinates.y
    return frame_ids, periods, ball, players


def _split_periods(
    frame_ids: NDArray[np.int64],
    periods: NDArray[np.int64],
    ball: NDArray[np.float64],
    players: Mapping[str, NDArray[np.float64]],
) -> tuple[dict[int, TrackingSequence], dict[int, NDArray[np.int64]]]:
    """Each period's tracking in metres, and its frame IDs."""

    tracking: dict[int, TrackingSequence] = {}
    frames: dict[int, NDArray[np.int64]] = {}
    for period in np.unique(periods):
        rows = periods == period
        tracking[int(period)] = TrackingSequence(
            timestamps=frame_ids[rows] / FRAME_RATE_HZ,
            ball=to_metres(ball[rows]),
            home_players=to_metres(players["home"][rows]),
            away_players=to_metres(players["away"][rows]),
        )
        frames[int(period)] = frame_ids[rows]
    return tracking, frames


def _event_type(value: str) -> EventType:
    try:
        return EventType(value)
    except ValueError:
        raise ValueError(f"unknown Metrica event type {value!r}") from None


def _parse_event(row: dict[str, str]) -> MatchEvent:
    end_frame = int(row["End Frame"])
    return MatchEvent(
        team=row["Team"],
        type=_event_type(row["Type"]),
        period=int(row["Period"]),
        start_frame=int(row["Start Frame"]),
        end_frame=end_frame or None,
    )


def load_events(path: Path) -> tuple[MatchEvent, ...]:
    with path.open(newline="") as handle:
        return tuple(_parse_event(row) for row in csv.DictReader(handle))


_cache: MatchCache[Match] = MatchCache()


def _game_files(game_dir: Path) -> tuple[Path, Path, Path]:
    name = game_dir.name
    paths = (
        game_dir / f"{name}_RawTrackingData_Home_Team.csv",
        game_dir / f"{name}_RawTrackingData_Away_Team.csv",
        game_dir / f"{name}_RawEventsData.csv",
    )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found (only the legacy CSV games are supported; "
                "Sample_Game_3 uses FIFA EPTS)"
            )
    return paths


def load_match(game_dir: Path) -> Match:
    """Load one legacy-CSV Metrica game directory, e.g. data/raw/metrica/data/Sample_Game_1.

    Parsing a game takes several seconds, so results are cached in memory for the life of
    the process. Loading the same directory again returns the same Match object, as
    long as none of its three files has changed (size and modification time). Because
    callers share it, all of its arrays are read-only; copy an array before modifying it.
    """

    game_dir = Path(game_dir)
    paths = _game_files(game_dir)
    return _cache.get(paths, lambda: _parse_match(game_dir, *paths))


def _parse_match(game_dir: Path, home_path: Path, away_path: Path, events_path: Path) -> Match:
    name = game_dir.name
    home_ids = _read_header(home_path, HOME)
    away_ids = _read_header(away_path, AWAY)
    _check_rows(home_path, away_path)
    tracking, frames = _load_tracking(home_path, away_path, len(home_ids), len(away_ids))

    return Match(
        match_id=name,
        tracking=tracking,
        frames=frames,
        events=load_events(events_path),
    )
