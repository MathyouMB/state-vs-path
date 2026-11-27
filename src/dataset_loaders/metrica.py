"""Load Metrica Sports sample games (legacy CSV format) into domain tracking types.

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
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from kloppy import metrica as kloppy_metrica
from numpy.typing import NDArray

from soccer_situation_domain.tracking import TrackingSequence

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
FRAME_RATE_HZ = 25
FRAME_SECONDS = 0.04  # 25 Hz

_HEADER_ROWS = 3
_LEADING_COLUMNS = 3  # Period, Frame, Time [s]


@dataclass(frozen=True)
class MetricaEvent:
    """One row of the Metrica event feed, kept close to the raw strings.

    Coordinates are in centre-origin metres (NaN when absent). end_frame is
    None when Metrica records 0 (instantaneous events such as a kick-off).
    """

    team: str
    type: str
    subtype: str | None
    period: int
    start_frame: int
    start_time: float
    end_frame: int | None
    end_time: float | None
    from_player: str | None
    to_player: str | None
    start_x: float
    start_y: float
    end_x: float
    end_y: float


@dataclass(frozen=True)
class MetricaMatch:
    """A Metrica game: per-period tracking plus the raw event feed.

    For each period, ``tracking[p]`` has arrays shaped:
        timestamps    (T,)             seconds on the match clock (does not reset at half-time)
        ball          (T, 2)           x, y metres; NaN when not tracked
        home_players  (T, n_home, 2)   x, y metres; NaN when the player is not on the pitch
        away_players  (T, n_away, 2)
    ``frames[p]`` gives the Metrica frame number of each row, for joining events.
    Player axis order follows ``home_player_ids`` / ``away_player_ids``, which use
    the same names as the event feed's From/To columns (e.g. "Player11").
    """

    match_id: str
    home_player_ids: tuple[str, ...]
    away_player_ids: tuple[str, ...]
    tracking: dict[int, TrackingSequence]
    frames: dict[int, NDArray[np.int64]]
    events: tuple[MetricaEvent, ...]


# --- coordinates ---------------------------------------------------------------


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


# --- raw-file checks (what kloppy does not verify) -------------------------------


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


# --- tracking (parsed by kloppy) ------------------------------------------------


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

    n = len(dataset.frames)
    frame_ids = np.empty(n, dtype=np.int64)
    periods = np.empty(n, dtype=np.int64)
    ball = np.full((n, 2), np.nan)
    players = {"home": np.full((n, n_home, 2), np.nan), "away": np.full((n, n_away, 2), np.nan)}
    for row, frame in enumerate(dataset.frames):
        frame_ids[row] = frame.frame_id
        periods[row] = frame.period.id
        if frame.ball_coordinates is not None:
            ball[row] = frame.ball_coordinates.x, frame.ball_coordinates.y
        for player, data in frame.players_data.items():
            side, index = slot[player]
            players[side][row, index] = data.coordinates.x, data.coordinates.y

    if np.any(np.diff(frame_ids) != 1):
        raise ValueError("frames are not contiguous")

    # Undo kloppy's y flip (see module docstring): back to Metrica's raw convention.
    for xy in (ball, players["home"], players["away"]):
        xy[..., 1] = 1.0 - xy[..., 1]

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


# --- events --------------------------------------------------------------------


def _optional(value: str) -> str | None:
    return value or None


def _parse_event(row: dict[str, str]) -> MetricaEvent:
    end_frame = int(row["End Frame"])
    return MetricaEvent(
        team=row["Team"],
        type=row["Type"],
        subtype=_optional(row["Subtype"]),
        period=int(row["Period"]),
        start_frame=int(row["Start Frame"]),
        start_time=float(row["Start Time [s]"]),
        end_frame=end_frame or None,
        end_time=float(row["End Time [s]"]) if end_frame else None,
        from_player=_optional(row["From"]),
        to_player=_optional(row["To"]),
        start_x=float(to_metres_x(float(row["Start X"]))),
        start_y=float(to_metres_y(float(row["Start Y"]))),
        end_x=float(to_metres_x(float(row["End X"]))),
        end_y=float(to_metres_y(float(row["End Y"]))),
    )


def load_events(path: Path) -> tuple[MetricaEvent, ...]:
    with path.open(newline="") as handle:
        return tuple(_parse_event(row) for row in csv.DictReader(handle))


# --- public entry point --------------------------------------------------------


_CacheKey = tuple[str, tuple[tuple[int, int], ...]]
_cache: dict[_CacheKey, MetricaMatch] = {}
CACHE_SIZE = 4  # matches kept in memory per process (a Metrica game is about 70 MB)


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


def _freeze(match: MetricaMatch) -> MetricaMatch:
    """Make every array read-only: cached matches are shared between callers."""

    for seq in match.tracking.values():
        for array in (seq.timestamps, seq.ball, seq.home_players, seq.away_players):
            array.flags.writeable = False
    for frame_ids in match.frames.values():
        frame_ids.flags.writeable = False
    return match


def load_match(game_dir: Path) -> MetricaMatch:
    """Load one legacy-CSV Metrica game directory, e.g. data/raw/metrica/data/Sample_Game_1.

    Parsing a game takes several seconds, so results are cached in memory for the life of
    the process. Loading the same directory again returns the same MetricaMatch object, as
    long as none of its three files has changed (size and modification time). Because
    callers share it, all of its arrays are read-only; copy an array before modifying it.
    """

    game_dir = Path(game_dir)
    paths = _game_files(game_dir)
    key = (str(game_dir.resolve()), tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in paths))
    if key not in _cache:
        if len(_cache) >= CACHE_SIZE:
            del _cache[next(iter(_cache))]  # evict the oldest entry
        _cache[key] = _freeze(_parse_match(game_dir, *paths))
    return _cache[key]


def _parse_match(
    game_dir: Path, home_path: Path, away_path: Path, events_path: Path
) -> MetricaMatch:
    name = game_dir.name
    home_ids = _read_header(home_path, "Home")
    away_ids = _read_header(away_path, "Away")
    _check_rows(home_path, away_path)
    tracking, frames = _load_tracking(home_path, away_path, len(home_ids), len(away_ids))

    events = load_events(events_path)
    known = set(home_ids) | set(away_ids)
    unknown = {p for e in events for p in (e.from_player, e.to_player) if p and p not in known}
    if unknown:
        raise ValueError(f"events reference players not in tracking: {sorted(unknown)}")

    return MetricaMatch(
        match_id=name,
        home_player_ids=home_ids,
        away_player_ids=away_ids,
        tracking=tracking,
        frames=frames,
        events=events,
    )
