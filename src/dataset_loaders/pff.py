"""Load PFF FC World Cup 2022 matches into the shared domain types.

Each match is four files under the PFF directory, named by PFF's game ID (e.g. 10517):

    Metadata/<id>.json           teams, pitch, fps (29.97)
    Rosters/<id>.json            players with team and shirt number
    Tracking Data/<id>.jsonl.bz2 broadcast tracking, one JSON frame per line
    Event Data/<id>.json         PFF event data (game, possession and foul events)

Of the 33 matches with tracking, 31 also have an event file; 10503 and 10508 do not
and cannot be loaded (``list_matches`` only returns complete matches).

Output types
------------
``soccer_situation_domain.match.Match``, the type every loader returns. Events are
translated into the shared ``EventType`` vocabulary (see ``_translate``).

Positions (docs/decisions.md, D4 and D7)
----------------------------------------
- Players: PFF's smoothed positions (a Kalman filter over the tracked trajectories),
  read by kloppy (``kloppy.pff``).
- Ball: PFF's *raw* ball (``balls``), read by this module. kloppy only reads the
  smoothed ball, which PFF builds from the event data by interpolating between event
  locations, so it would leak where the next event happens into a situation.
- Positions marked ESTIMATED (off-camera) are used like any other (D4).

Coordinates: PFF's own, per its tracking specification: centre origin, metres, x
along the touchlines, y pointing up, the same as the Metrica loader.

Frame rate (D5): resampled to 25 Hz
-----------------------------------
PFF frames are numbered on the video clock: frame ``n`` is at ``n / 29.97`` seconds.
Some frames are deliberately duplicated (one copy per possession event); the first
copy is kept. Each period is then linearly interpolated onto a 25 Hz grid on the same
clock: output frame ``k`` is at ``k / 25`` seconds, so ``timestamps = k / 25``. A
coordinate is NaN at an output frame if either neighbouring input frame lacks it, or
if the two neighbours are more than 1.5 input frames apart (a gap in the tracking).

Events are placed at ``round(startTime * 25)``, clipped to their period; ``startTime``
is on the same video clock (it matches the tracking's own event frames to within one
29.97 Hz frame).

Periods 1-2 are the halves and 3-4 extra time. Any later period (a penalty shoot-out)
is not open play and is dropped.
"""

from __future__ import annotations

import bz2
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from kloppy import pff
from kloppy.domain import Frame, Ground
from numpy.typing import NDArray

from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import FRAME_RATE_HZ, TrackingSequence

from ._cache import MatchCache

MAX_PERIOD = 4  # 1-2 halves, 3-4 extra time; a shoot-out (5) is dropped
_NAN = float("nan")

SET_PIECES = {
    "K": "KICK OFF",
    "T": "THROW IN",
    "F": "FREE KICK",
    "G": "GOAL KICK",
    "C": "CORNER KICK",
    "P": "PENALTY",
    "D": "DROP BALL",
}
PASSES = {"PA": "passOutcomeType", "CR": "crossOutcomeType"}
PASS_LOST = {"D", "B"}  # defended (intercepted), blocked
TOUCHES = {"IT", "RE", "TC", "BC", "CL"}  # initial touch, rebound, touch, ball carry, clearance
# Event types after which the acting team is on the ball (``on_ball`` in ``_translate``).
_ON_BALL = frozenset(
    {EventType.PASS, EventType.BALL_LOST, EventType.SHOT, EventType.RECOVERY, EventType.SET_PIECE}
)

_cache: MatchCache[Match] = MatchCache()


# --- files ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Files:
    metadata: Path
    roster: Path
    tracking: Path
    events: Path

    def all(self) -> tuple[Path, Path, Path, Path]:
        return self.metadata, self.roster, self.tracking, self.events


def _match_files(pff_dir: Path, match_id: str) -> _Files:
    return _Files(
        metadata=pff_dir / "Metadata" / f"{match_id}.json",
        roster=pff_dir / "Rosters" / f"{match_id}.json",
        tracking=pff_dir / "Tracking Data" / f"{match_id}.jsonl.bz2",
        events=pff_dir / "Event Data" / f"{match_id}.json",
    )


def list_matches(pff_dir: Path) -> list[str]:
    """PFF game IDs with all four files (tracking, events, metadata and roster)."""

    ids = (
        p.name.removesuffix(".jsonl.bz2")
        for p in (Path(pff_dir) / "Tracking Data").glob("*.jsonl.bz2")
    )
    return sorted(
        (i for i in ids if all(p.is_file() for p in _match_files(Path(pff_dir), i).all())),
        key=int,
    )


# --- resampling to 25 Hz ---------------------------------------------------------------


def resample(
    times: NDArray[np.float64], values: NDArray[np.float64], source_hz: float
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Linearly interpolate ``values`` (first axis = time) onto a 25 Hz grid.

    Returns ``(frames, resampled)`` where output frame ``k`` is at ``k / 25`` seconds,
    covering ``[times[0], times[-1]]``. NaN if either neighbour is NaN, or if the
    neighbours are more than 1.5 source frames apart.
    """

    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("need at least two strictly increasing source times")
    first = math.ceil(round(times[0] * FRAME_RATE_HZ, 6))
    last = math.floor(round(times[-1] * FRAME_RATE_HZ, 6))
    frames = np.arange(first, last + 1, dtype=np.int64)
    grid = frames / FRAME_RATE_HZ

    lo = np.clip(np.searchsorted(times, grid, side="right") - 1, 0, len(times) - 2)
    hi = lo + 1
    span = times[hi] - times[lo]
    weight = np.clip((grid - times[lo]) / span, 0.0, 1.0)
    shape = (-1,) + (1,) * (values.ndim - 1)
    w = weight.reshape(shape)
    out = values[lo] * (1 - w) + values[hi] * w
    out = np.where(w == 0, values[lo], np.where(w == 1, values[hi], out))
    out[span > 1.5 / source_hz] = np.nan
    return frames, out


# --- tracking ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tracking:
    home_ids: tuple[str, ...]
    away_ids: tuple[str, ...]
    tracking: dict[int, TrackingSequence]
    frames: dict[int, NDArray[np.int64]]
    side_of_player: dict[str, str]


def _raw_ball(tracking_path: Path) -> dict[int, tuple[float, float]]:
    """frameNum -> raw (x, y) ball position; first copy of duplicated frames; no entry if absent."""

    ball: dict[int, tuple[float, float]] = {}
    seen: set[int] = set()
    with bz2.open(tracking_path, "rt") as handle:
        for line in handle:
            frame = json.loads(line)
            number = int(frame["frameNum"])
            if number in seen:
                continue
            seen.add(number)
            balls = frame.get("balls") or []
            if len(balls) == 1 and balls[0].get("x") is not None:
                ball[number] = (float(balls[0]["x"]), float(balls[0]["y"]))
    return ball


def _load_tracking(files: _Files) -> _Tracking:
    dataset = pff.load_tracking(
        meta_data=files.metadata,
        roster_meta_data=files.roster,
        raw_data=files.tracking,
        coordinates="secondspectrum",
        only_alive=False,
    )
    if dataset.metadata.frame_rate is None:
        raise ValueError(f"{files.metadata.name}: no frame rate")
    fps = float(dataset.metadata.frame_rate)
    teams = {(HOME if t.ground == Ground.HOME else AWAY): t for t in dataset.metadata.teams}
    if set(teams) != {HOME, AWAY}:
        raise ValueError(f"{files.metadata.name}: expected a home and an away team")
    ids = {side: tuple(str(p.player_id) for p in teams[side].players) for side in (HOME, AWAY)}
    slot = {pid: (side, i) for side in (HOME, AWAY) for i, pid in enumerate(ids[side])}

    unique: dict[int, Frame] = {}
    for frame in dataset.records:
        unique.setdefault(frame.frame_id, frame)  # PFF duplicates frames on purpose
    ordered = [unique[n] for n in sorted(unique)]

    raw_ball = _raw_ball(files.tracking)
    n = len(ordered)
    numbers = np.array([f.frame_id for f in ordered], dtype=np.int64)
    periods = np.array([f.period.id for f in ordered], dtype=np.int64)
    ball = np.array([raw_ball.get(int(k), (_NAN, _NAN)) for k in numbers], dtype=np.float64)
    players = {side: np.full((n, len(ids[side]), 2), np.nan) for side in (HOME, AWAY)}
    for row, frame in enumerate(ordered):
        for player, data in frame.players_data.items():
            key = str(player.player_id)
            if key not in slot:
                raise ValueError(f"tracking has player {key} not in the roster")
            side, index = slot[key]
            players[side][row, index] = data.coordinates.x, data.coordinates.y

    tracking: dict[int, TrackingSequence] = {}
    frames: dict[int, NDArray[np.int64]] = {}
    for period in sorted(set(periods.tolist())):
        if period > MAX_PERIOD:
            continue
        rows = periods == period
        times = numbers[rows] / fps
        k, home = resample(times, players[HOME][rows], fps)
        _, away = resample(times, players[AWAY][rows], fps)
        _, ball_25 = resample(times, ball[rows], fps)
        tracking[period] = TrackingSequence(
            timestamps=k / FRAME_RATE_HZ, ball=ball_25, home_players=home, away_players=away
        )
        frames[period] = k
    side_of_player = {pid: side for pid, (side, _) in slot.items()}
    return _Tracking(ids[HOME], ids[AWAY], tracking, frames, side_of_player)


# --- events --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Record:
    type: EventType
    subtype: str | None
    team: str
    from_player: str | None = None
    to_player: str | None = None


def _id(value: object) -> str | None:
    return None if value is None else str(value)


def _other(side: str) -> str:
    return AWAY if side == HOME else HOME


def _translate(
    event: Mapping[str, Any], on_ball: str | None, side_of_player: Mapping[str, str]
) -> list[_Record]:
    """Metrica-vocabulary records for one PFF event record.

    ``on_ball`` is the team of the previous on-ball action (used for BALL OUT, which
    PFF records without a team, and to spot changes of possession).

    Mapping to the vocabulary used by ``segmentation.possessions``:
        set-piece type K/T/F/G/C/P/D   SET PIECE (restart type), then the action below
        pass or cross, complete         PASS
        pass or cross, out / stoppage   PASS (an OUT event or a foul closes it)
        pass or cross, defended/blocked BALL LOST
        shot                            SHOT
        touch, rebound, carry or
          clearance by the other team   RECOVERY (same team: dropped)
        challenge                       CHALLENGE (ignored by segmentation)
        OUT (ball out of play)          BALL OUT, credited to the team last on the ball
        a foul on the record            FAULT RECEIVED, credited to the fouled player's team
    Substitutions, period ends and on/off records are dropped.
    """

    game = event.get("gameEvents") or {}
    possession = event.get("possessionEvents") or {}
    kind = game.get("gameEventType")
    if kind == "OUT":
        return [_Record(EventType.BALL_OUT, game.get("outType"), on_ball)] if on_ball else []
    home_team = game.get("homeTeam")
    if home_team is None:
        return []
    team = HOME if home_team else AWAY
    player = _id(game.get("playerId"))
    out: list[_Record] = []

    set_piece = SET_PIECES.get(game.get("setpieceType") or "")
    if set_piece:
        out.append(_Record(EventType.SET_PIECE, set_piece, team, player))

    action = possession.get("possessionEventType")
    if action in PASSES:
        outcome = possession.get(PASSES[action])
        receiver = _id(possession.get("receiverPlayerId") or possession.get("targetPlayerId"))
        label = f"{action} {outcome}" if outcome else action
        if outcome in PASS_LOST:
            out.append(_Record(EventType.BALL_LOST, label, team, player, receiver))
        else:
            out.append(_Record(EventType.PASS, label, team, player, receiver))
    elif action == "SH":
        out.append(_Record(EventType.SHOT, possession.get("shotOutcomeType"), team, player))
    elif action in TOUCHES and on_ball is not None and team != on_ball:
        out.append(_Record(EventType.RECOVERY, action, team, player))
    elif action == "CH":
        out.append(_Record(EventType.CHALLENGE, None, team, player))

    fouls = event.get("fouls") or {}
    if fouls.get("foulType"):
        victim = _id(fouls.get("victimPlayerId"))
        culprit = _id(fouls.get("finalCulpritPlayerId") or fouls.get("onFieldCulpritPlayerId"))
        if victim is not None and victim in side_of_player:
            fouled = side_of_player[victim]
        elif culprit is not None and culprit in side_of_player:
            fouled = _other(side_of_player[culprit])
        else:
            fouled = team
        out.append(_Record(EventType.FAULT_RECEIVED, fouls.get("foulType"), fouled, victim))
    return out


def _convert_events(
    events: Sequence[Mapping[str, Any]],
    frames: Mapping[int, NDArray[np.int64]],
    side_of_player: Mapping[str, str],
) -> tuple[MatchEvent, ...]:
    converted: list[MatchEvent] = []
    on_ball: str | None = None
    for event in sorted(events, key=lambda e: (e["gameEvents"]["period"], e["startTime"])):
        period = int(event["gameEvents"]["period"])
        if period not in frames:
            continue
        first, last = int(frames[period][0]), int(frames[period][-1])
        frame = min(max(round(float(event["startTime"]) * FRAME_RATE_HZ), first), last)
        balls = event.get("ball") or []
        x, y = (
            (float(balls[0]["x"]), float(balls[0]["y"]))
            if balls and balls[0].get("x") is not None
            else (_NAN, _NAN)
        )
        for record in _translate(event, on_ball, side_of_player):
            if record.type in _ON_BALL:
                on_ball = record.team
            converted.append(
                MatchEvent(
                    team=record.team,
                    type=record.type,
                    subtype=record.subtype,
                    period=period,
                    start_frame=frame,
                    start_time=frame / FRAME_RATE_HZ,
                    end_frame=None,
                    end_time=None,
                    from_player=record.from_player,
                    to_player=record.to_player,
                    start_x=x,
                    start_y=y,
                    end_x=_NAN,
                    end_y=_NAN,
                )
            )
    return tuple(converted)


# --- public entry point --------------------------------------------------------------


def load_match(pff_dir: Path, match_id: str) -> Match:
    """Load one PFF match, e.g. ``load_match(Path("data/raw/pff-world-cup-2022"), "10517")``.

    Cached in memory per process like the other loaders: loading the same match again
    returns the same object (arrays read-only) until one of its files changes.
    """

    files = _match_files(Path(pff_dir), str(match_id))
    missing = [p.name for p in files.all() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"PFF match {match_id} is missing {missing} under {pff_dir}")
    return _cache.get(files.all(), lambda: _parse_match(str(match_id), files))


def _parse_match(match_id: str, files: _Files) -> Match:
    loaded = _load_tracking(files)
    raw_events = json.loads(files.events.read_text())
    events = _convert_events(raw_events, loaded.frames, loaded.side_of_player)

    known = set(loaded.home_ids) | set(loaded.away_ids)
    unknown = {p for e in events for p in (e.from_player, e.to_player) if p and p not in known}
    if unknown:
        raise ValueError(f"events reference players not in the roster: {sorted(unknown)}")

    return Match(
        match_id=match_id,
        home_player_ids=loaded.home_ids,
        away_player_ids=loaded.away_ids,
        tracking=loaded.tracking,
        frames=loaded.frames,
        events=events,
    )
