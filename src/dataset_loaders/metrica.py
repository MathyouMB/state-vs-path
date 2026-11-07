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

Coordinates are converted from Metrica's normalised [0, 1] pitch (origin top
left, y pointing down) to centre-origin metres with y pointing up:
    x_m = (x - 0.5) * 105
    y_m = (0.5 - y) * 68
Attacking direction is left as recorded (teams swap ends at half-time).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.tracking import TrackingSequence

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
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


# --- tracking ------------------------------------------------------------------


@dataclass(frozen=True)
class _TeamFile:
    team: str
    player_ids: tuple[str, ...]
    meta: NDArray[np.float64]  # (N, 3): period, frame, time
    players: NDArray[np.float64]  # (N, n_players, 2), Metrica units
    ball: NDArray[np.float64]  # (N, 2), Metrica units


def _read_team_file(path: Path, expected_team: str) -> _TeamFile:
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        team_row, _jersey_row, name_row = (next(reader) for _ in range(_HEADER_ROWS))

    teams = {label for label in team_row[_LEADING_COLUMNS:] if label}
    if teams != {expected_team}:
        raise ValueError(f"{path.name}: expected team label {expected_team!r}, found {teams}")
    if name_row[-2:] != ["Ball", ""]:
        raise ValueError(f"{path.name}: expected final Ball x,y columns, found {name_row[-2:]}")

    player_names = name_row[_LEADING_COLUMNS:-2]
    player_ids = tuple(player_names[0::2])
    if len(player_names) % 2 or any(player_names[1::2]):
        raise ValueError(f"{path.name}: player columns are not x,y pairs")

    data = np.loadtxt(path, delimiter=",", skiprows=_HEADER_ROWS, dtype=np.float64, ndmin=2)
    if data.shape[1] != len(name_row):
        raise ValueError(f"{path.name}: {data.shape[1]} data columns, header has {len(name_row)}")

    players = data[:, _LEADING_COLUMNS:-2].reshape(len(data), len(player_ids), 2)
    return _TeamFile(
        team=expected_team,
        player_ids=player_ids,
        meta=data[:, :_LEADING_COLUMNS],
        players=players,
        ball=data[:, -2:],
    )


def _validate_sync(home: _TeamFile, away: _TeamFile) -> None:
    if home.meta.shape != away.meta.shape:
        raise ValueError(f"home has {len(home.meta)} frames, away has {len(away.meta)}")
    if not np.array_equal(home.meta[:, :2], away.meta[:, :2]):
        raise ValueError("home and away files disagree on period/frame")
    if not np.allclose(home.meta[:, 2], away.meta[:, 2]):
        raise ValueError("home and away files disagree on timestamps")
    if not np.array_equal(home.ball, away.ball, equal_nan=True):
        raise ValueError("home and away files disagree on ball position")

    frames = home.meta[:, 1]
    if np.any(np.diff(frames) != 1):
        raise ValueError("frames are not contiguous")
    if not np.allclose(home.meta[:, 2], frames * FRAME_SECONDS):
        raise ValueError(f"timestamps do not match frame * {FRAME_SECONDS}s")

    for name, xy in (("ball", home.ball), ("home", home.players), ("away", away.players)):
        if np.any(np.isnan(xy[..., 0]) != np.isnan(xy[..., 1])):
            raise ValueError(f"{name}: x and y are not missing together")


def _split_periods(
    home: _TeamFile, away: _TeamFile
) -> tuple[dict[int, TrackingSequence], dict[int, NDArray[np.int64]]]:
    periods = home.meta[:, 0].astype(np.int64)
    tracking: dict[int, TrackingSequence] = {}
    frames: dict[int, NDArray[np.int64]] = {}
    for period in np.unique(periods):
        rows = periods == period
        tracking[int(period)] = TrackingSequence(
            timestamps=home.meta[rows, 2].copy(),
            ball=to_metres(home.ball[rows]),
            home_players=to_metres(home.players[rows]),
            away_players=to_metres(away.players[rows]),
        )
        frames[int(period)] = home.meta[rows, 1].astype(np.int64)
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


def load_match(game_dir: Path) -> MetricaMatch:
    """Load one legacy-CSV Metrica game directory, e.g. data/raw/metrica/data/Sample_Game_1."""

    game_dir = Path(game_dir)
    name = game_dir.name
    home_path = game_dir / f"{name}_RawTrackingData_Home_Team.csv"
    away_path = game_dir / f"{name}_RawTrackingData_Away_Team.csv"
    events_path = game_dir / f"{name}_RawEventsData.csv"
    for path in (home_path, away_path, events_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found (only the legacy CSV games are supported; "
                "Sample_Game_3 uses FIFA EPTS)"
            )

    home = _read_team_file(home_path, "Home")
    away = _read_team_file(away_path, "Away")
    _validate_sync(home, away)
    tracking, frames = _split_periods(home, away)

    events = load_events(events_path)
    known = set(home.player_ids) | set(away.player_ids)
    unknown = {p for e in events for p in (e.from_player, e.to_player) if p and p not in known}
    if unknown:
        raise ValueError(f"events reference players not in tracking: {sorted(unknown)}")

    return MetricaMatch(
        match_id=name,
        home_player_ids=home.player_ids,
        away_player_ids=away.player_ids,
        tracking=tracking,
        frames=frames,
        events=events,
    )
