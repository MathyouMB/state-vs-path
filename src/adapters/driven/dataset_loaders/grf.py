"""Load Google Research Football games into the shared domain types.

The games are Radke and Tilbury's 3,000 simulated matches ("Simulating Tracking Data to
Advance Sports Analytics Research", AAMAS 2025; github.com/Dtradke/grf_tracking_data),
played by GRF's built-in AI on both sides. They are synthetic play: never part of the
evaluation corpus (docs/decisions.md, D15, D33). Files::

    gfootball_results_games_<first>-<last>.csv    three games each, one row per entity per step

Columns: ``GAME_ID, TIMESTEP, TEAM_0_SCORE, TEAM_1_SCORE, PLAYER_ID, TEAM_ID, PLAYER_ROLE,
LOCATION_X/Y/Z, VELOCITY_X/Y/Z, ON_BALL``. The ball has ``PLAYER_ID`` -1; team 0's players
are 0-10 and team 1's are 100-110.

Output types
------------
``soccer_situation_domain.match.Match``. A game is ``grf-<game>`` (``grf-0042``), one
period of 3,001 steps. Team 0 is home, team 1 away.

Tracking
--------
- Time: one GRF step is 0.1 s (``STEP_HZ``), so a game is five minutes of play. Positions
  are resampled to 25 Hz by linear interpolation (D5). Frames are numbered from 0.
- Coordinates: GRF's pitch runs x from -1 to 1 and y from -0.42 to 0.42, with y pointing
  down the screen. It is not drawn to scale, so x and y are stretched separately onto
  105 x 68 m, and y is negated so it points up.
- Teams never swap ends: team 0 defends the -x goal all game.

Events
------
GRF records no events, only which player has the ball (``ON_BALL``), the score and where
the ball is. ``derive_events`` turns those into the shared ``EventType`` vocabulary:
a change of owner within a team is a PASS, a change of team is the loser's BALL LOST
and the winner's RECOVERY, the ball leaving the pitch is a BALL OUT, a goal is a SHOT,
and the first owner after a goal, the ball going out or kick-off takes a SET PIECE.
Shots that miss or are saved are not recognised; they count as a BALL OUT or a turnover.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain import (
    AWAY,
    FRAME_RATE_HZ,
    HOME,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    EventType,
    Match,
    MatchEvent,
    TrackingSequence,
    freeze,
)

from .match_cache import CacheKey, file_key

FILE_NAME = re.compile(r"gfootball_results_games_(\d+)-(\d+)\.csv")
MATCH_PREFIX = "grf-"
PERIOD = 1

STEP_HZ = 10
FRAMES_PER_STEP = FRAME_RATE_HZ / STEP_HZ

# GRF's pitch in its own units: x in [-1, 1], y in [-0.42, 0.42] (y down the screen).
HALF_LENGTH_UNITS = 1.0
HALF_WIDTH_UNITS = 0.42
METRES_PER_X_UNIT = PITCH_LENGTH_M / 2 / HALF_LENGTH_UNITS
METRES_PER_Y_UNIT = PITCH_WIDTH_M / 2 / HALF_WIDTH_UNITS

BALL_ID = -1
TEAM_SIDES = {0: HOME, 1: AWAY}
NO_OWNER = -1

# The score changes a few steps after the ball crosses the goal line; a crossing followed
# by a goal within this many steps is the goal, not a BALL OUT.
GOAL_AFTER_CROSSING_STEPS = round(1.0 * STEP_HZ)


def match_id(game: int) -> str:
    return f"{MATCH_PREFIX}{game:04d}"


def _game(match_id: str) -> int:
    if not match_id.startswith(MATCH_PREFIX) or not match_id[len(MATCH_PREFIX) :].isdigit():
        raise ValueError(f"not a GRF match ID: {match_id!r} (expected e.g. 'grf-0042')")
    return int(match_id[len(MATCH_PREFIX) :])


def _game_files(root: Path) -> dict[int, Path]:
    """Each game's file under ``root``."""

    if not root.is_dir():
        return {}

    files: dict[int, Path] = {}
    for path in root.iterdir():
        name = FILE_NAME.fullmatch(path.name)
        if name is None:
            continue

        first, last = int(name.group(1)), int(name.group(2))
        for game in range(first, last + 1):
            files[game] = path

    return files


def list_matches(root: Path) -> list[str]:
    """The match IDs of every game under the GRF directory, in game order."""

    return [match_id(game) for game in sorted(_game_files(Path(root)))]


@dataclass(frozen=True)
class GrfGame:
    """One game as recorded, one row per GRF step, in GRF's own units.

    positions      (steps, 1 + n_home + n_away, 2)   the ball, then home, then away
    owner_team     (steps,)                           0, 1, or NO_OWNER
    owner_player   (steps,)                           the owner's PLAYER_ID, or NO_OWNER
    score          (steps, 2)                         team 0's and team 1's goals
    n_home, n_away                                    players per team
    """

    positions: NDArray[np.float64]
    owner_team: NDArray[np.int64]
    owner_player: NDArray[np.int64]
    score: NDArray[np.int64]
    n_home: int
    n_away: int


def _read_file(path: Path) -> dict[int, GrfGame]:
    """Every game in one GRF file."""

    rows: dict[int, list[tuple[int, int, int, float, float, bool, int, int]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.setdefault(int(row["GAME_ID"]), []).append(
                (
                    int(row["TIMESTEP"]),
                    int(row["PLAYER_ID"]),
                    int(row["TEAM_ID"]),
                    float(row["LOCATION_X"]),
                    float(row["LOCATION_Y"]),
                    row["ON_BALL"] == "True",
                    int(row["TEAM_0_SCORE"]),
                    int(row["TEAM_1_SCORE"]),
                )
            )

    return {game: _game_from_rows(game_rows) for game, game_rows in rows.items()}


def _game_from_rows(rows: list[tuple[int, int, int, float, float, bool, int, int]]) -> GrfGame:
    home_ids = sorted({player for _, player, team, *_ in rows if team == 0})
    away_ids = sorted({player for _, player, team, *_ in rows if team == 1})
    slot = {BALL_ID: 0}
    slot.update({player: 1 + i for i, player in enumerate(home_ids)})
    slot.update({player: 1 + len(home_ids) + i for i, player in enumerate(away_ids)})

    steps = 1 + max(step for step, *_ in rows)
    positions = np.full((steps, len(slot), 2), np.nan)
    owner_team = np.full(steps, NO_OWNER, dtype=np.int64)
    owner_player = np.full(steps, NO_OWNER, dtype=np.int64)
    score = np.zeros((steps, 2), dtype=np.int64)
    for step, player, team, x, y, on_ball, team_0_score, team_1_score in rows:
        positions[step, slot[player]] = (x, y)
        score[step] = (team_0_score, team_1_score)
        if on_ball and player != BALL_ID:
            owner_team[step] = team
            owner_player[step] = player

    return GrfGame(positions, owner_team, owner_player, score, len(home_ids), len(away_ids))


@lru_cache(maxsize=1)
def _cached_file(key: CacheKey) -> dict[int, GrfGame]:
    """The games of the file ``key`` identifies (its path, size and modification time)."""

    ((path, _, _),) = key
    return _read_file(Path(path))


def read_game(root: Path, game: int) -> GrfGame:
    """One game as recorded. The last file read is kept, since it holds three games."""

    files = _game_files(Path(root))
    if game not in files:
        raise FileNotFoundError(f"GRF game {game} is not in any file under {root}")

    return _cached_file(file_key([files[game]]))[game]


def to_metres(positions: NDArray[np.float64]) -> NDArray[np.float64]:
    """GRF pitch units to centre-origin metres with y up."""

    metres = np.empty_like(positions)
    metres[..., 0] = positions[..., 0] * METRES_PER_X_UNIT
    metres[..., 1] = -positions[..., 1] * METRES_PER_Y_UNIT
    return metres


def step_frame(step: int) -> int:
    """The 25 Hz frame at a GRF step's time."""

    return round(step * FRAMES_PER_STEP)


def resample(positions: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-step positions linearly interpolated onto the 25 Hz frames."""

    steps = positions.shape[0]
    step_times = np.arange(steps) / STEP_HZ
    frame_times = np.arange(step_frame(steps - 1) + 1) / FRAME_RATE_HZ

    flat = positions.reshape(steps, -1)
    columns = [np.interp(frame_times, step_times, flat[:, i]) for i in range(flat.shape[1])]
    return np.stack(columns, axis=1).reshape(len(frame_times), *positions.shape[1:])


def _ball_off_pitch(ball: NDArray[np.float64]) -> NDArray[np.bool_]:
    return (np.abs(ball[:, 0]) > HALF_LENGTH_UNITS) | (np.abs(ball[:, 1]) > HALF_WIDTH_UNITS)


@dataclass(frozen=True)
class _Touch:
    team: int
    player: int
    step: int


def derive_events(game: GrfGame) -> tuple[MatchEvent, ...]:
    """The game's events in the shared vocabulary, from ball ownership, the score and the
    ball leaving the pitch (see the module docstring). Frames are 25 Hz frames."""

    goal_steps = {
        int(step) + 1: int(np.argmax(change))
        for step, change in enumerate(np.diff(game.score, axis=0))
        if change.any()
    }
    off_pitch = _ball_off_pitch(game.positions[:, 0])
    crossings = {int(step) + 1 for step in np.flatnonzero(off_pitch[1:] & ~off_pitch[:-1])}

    events: list[MatchEvent] = []

    def add(team: int, kind: EventType, start_step: int, end_step: int | None = None) -> None:
        end = None if end_step is None else step_frame(end_step)
        events.append(MatchEvent(TEAM_SIDES[team], kind, PERIOD, step_frame(start_step), end))

    restart_pending = True
    last: _Touch | None = None
    for step in range(len(game.owner_team)):
        if step in goal_steps:
            scorer = goal_steps[step]
            shot_step = last.step if last is not None and last.team == scorer else step
            add(scorer, EventType.SHOT, shot_step, step)
            restart_pending, last = True, None
            continue

        goal_follows = any(
            step <= goal_step <= step + GOAL_AFTER_CROSSING_STEPS for goal_step in goal_steps
        )
        if step in crossings and not goal_follows and last is not None:
            add(last.team, EventType.BALL_OUT, step)
            restart_pending, last = True, None

        team = int(game.owner_team[step])
        if team == NO_OWNER:
            continue

        player = int(game.owner_player[step])
        if restart_pending:
            add(team, EventType.SET_PIECE, step)
            restart_pending = False
        elif last is None:
            add(team, EventType.RECOVERY, step)
        elif last.team != team:
            add(last.team, EventType.BALL_LOST, last.step)
            add(team, EventType.RECOVERY, step)
        elif last.player != player:
            add(team, EventType.PASS, last.step, step)

        last = _Touch(team, player, step)

    return tuple(events)


def load_match(root: Path, match_id: str) -> Match:
    """Load one GRF game, e.g. ``load_match(Path("data/raw/grf_tracking_data"), "grf-0042")``."""

    game = read_game(Path(root), _game(match_id))
    metres = resample(to_metres(game.positions))
    frames = np.arange(len(metres), dtype=np.int64)

    home_end = 1 + game.n_home
    tracking = TrackingSequence(
        timestamps=frames / FRAME_RATE_HZ,
        ball=np.ascontiguousarray(metres[:, 0]),
        home_players=np.ascontiguousarray(metres[:, 1:home_end]),
        away_players=np.ascontiguousarray(metres[:, home_end:]),
    )

    return freeze(Match(match_id, {PERIOD: tracking}, {PERIOD: frames}, derive_events(game)))
