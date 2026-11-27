"""Load IDSSE matches (DFL/Sportec XML) into the same types as the Metrica loader.

IDSSE (Bassek et al., 2025) has 7 Bundesliga / 2. Bundesliga matches. Each match is
three files in one directory, named by its DFL match ID (e.g. ``DFL-MAT-J03WMX``):

    DFL_02_01_matchinformation_<competition>_<match>.xml          teams, players, pitch
    DFL_03_02_events_raw_<competition>_<match>.xml                annotated events
    DFL_04_03_positions_raw_observed_<competition>_<match>.xml    25 Hz optical tracking

Output types
------------
Until the loaders share common domain types, this returns Metrica's ``MetricaMatch``
and ``MetricaEvent``, so segmentation and everything after it run unchanged. Events
are translated into Metrica's event vocabulary (see ``_translate``).

Parsing
-------
Tracking and events are both parsed by kloppy (``kloppy.sportec``). Tracking positions
were checked against the raw XML and match exactly.

Coordinates: centre origin, metres, x along the pitch, y pointing up, the same as the
Metrica loader. The tracking files already use this (kloppy's "sportec" tracking
system). Event files use a corner origin, so events are requested in kloppy's
"secondspectrum" system, which matches tracking.

Time and frames: tracking frames carry DFL frame numbers (``N``, 25 Hz; period 1
starts at 10000, period 2 at 100000), so ``timestamps = N / 25``. Events are aligned
to tracking on absolute wall-clock time: each period's first tracking frame has an
absolute time ``T`` in the raw XML, and kloppy gives each event's absolute time. An
event's frame is the period's first frame plus the elapsed seconds times 25, clipped
to the period.

Known limitation: IDSSE's raw events are annotated far less precisely than Metrica's.
At its frame, a pass or shot starts a median of about 5-6 m from the tracked ball (90th
percentile about 20 m), against 0.35 m for Metrica, and no constant time shift fixes
it. Event times are good to roughly a second, which is enough for possession
segmentation, but event positions should not be treated as exact.

Players: every player in the match sheet has a slot; positions are NaN while a player
is not on the pitch. The ball is present in every frame, including dead-ball frames
(Metrica leaves the ball NaN when it is not tracked).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np
from kloppy import sportec
from kloppy.domain import (
    BallOutEvent,
    CardEvent,
    Event,
    FoulCommittedEvent,
    Ground,
    PassEvent,
    PassResult,
    Player,
    Point,
    RecoveryEvent,
    SetPieceQualifier,
    ShotEvent,
    Team,
)
from numpy.typing import NDArray

from soccer_situation_domain.tracking import TrackingSequence

from ._cache import MatchCache
from .metrica import MetricaEvent, MetricaMatch

FRAME_RATE_HZ = 25
HOME, AWAY = "Home", "Away"
_SECTIONS = {"firstHalf": 1, "secondHalf": 2}
_FRAMESET_HEAD = re.compile(
    rb'<FrameSet [^>]*?GameSection="(\w+)"[^>]*>\s*<Frame N="(\d+)" T="([^"]+)"'
)
_NAN = float("nan")

_cache: MatchCache[MetricaMatch] = MatchCache()


@dataclass(frozen=True)
class _PeriodClock:
    """A period's first and last tracking frame, and the absolute time of the first."""

    first_frame: int
    last_frame: int
    start: datetime

    def frame_at(self, moment: datetime) -> int:
        frame = self.first_frame + round((moment - self.start).total_seconds() * FRAME_RATE_HZ)
        return min(max(frame, self.first_frame), self.last_frame)


@dataclass(frozen=True)
class _Record:
    """One Metrica-vocabulary event produced from a kloppy event."""

    type: str
    subtype: str | None
    team: str


# --- files ---------------------------------------------------------------------------


def _match_files(idsse_dir: Path, match_id: str) -> tuple[Path, Path, Path] | None:
    """(match information, events, positions) for a match, or None if any is missing."""

    found = []
    for kind in ("02_01_matchinformation", "03_02_events_raw", "04_03_positions_raw_observed"):
        hits = sorted(idsse_dir.glob(f"DFL_{kind}_*_{match_id}.xml"))
        if len(hits) != 1:
            return None
        found.append(hits[0])
    return found[0], found[1], found[2]


def list_matches(idsse_dir: Path) -> list[str]:
    """DFL match IDs in ``idsse_dir`` that have all three files."""

    ids = {
        path.stem.rsplit("_", 1)[-1]
        for path in Path(idsse_dir).glob("DFL_04_03_positions_raw_observed_*.xml")
    }
    return sorted(i for i in ids if _match_files(Path(idsse_dir), i) is not None)


def _period_starts(positions_path: Path) -> dict[int, tuple[int, datetime]]:
    """(first frame N, absolute time T) of each period, read from the raw positions XML."""

    starts: dict[int, tuple[int, datetime]] = {}
    for section, frame, moment in _FRAMESET_HEAD.findall(positions_path.read_bytes()):
        period = _SECTIONS.get(section.decode())
        if period is None:
            raise ValueError(f"{positions_path.name}: unknown GameSection {section.decode()!r}")
        candidate = (int(frame), datetime.fromisoformat(moment.decode()))
        if period not in starts or candidate[0] < starts[period][0]:
            starts[period] = candidate
    if not starts:
        raise ValueError(f"{positions_path.name}: no FrameSet/Frame elements found")
    return starts


# --- tracking ------------------------------------------------------------------------


def _side(team: Team | None) -> str | None:
    if team is None:
        return None
    return HOME if team.ground == Ground.HOME else AWAY


@dataclass(frozen=True)
class _Tracking:
    home_ids: tuple[str, ...]
    away_ids: tuple[str, ...]
    tracking: dict[int, TrackingSequence]
    frames: dict[int, NDArray[np.int64]]


def _load_tracking(meta_path: Path, positions_path: Path) -> _Tracking:
    dataset = sportec.load_tracking(
        meta_data=meta_path, raw_data=positions_path, coordinates="sportec", only_alive=False
    )
    teams = {_side(team): team for team in dataset.metadata.teams}
    if set(teams) != {HOME, AWAY}:
        raise ValueError(f"{meta_path.name}: expected a home and an away team, got {set(teams)}")
    ids = {side: tuple(p.player_id for p in teams[side].players) for side in (HOME, AWAY)}
    slot = {
        player.player_id: (side, index)
        for side in (HOME, AWAY)
        for index, player in enumerate(teams[side].players)
    }

    n = len(dataset.records)
    frame_ids = np.empty(n, dtype=np.int64)
    periods = np.empty(n, dtype=np.int64)
    ball = np.full((n, 2), np.nan)
    players = {side: np.full((n, len(ids[side]), 2), np.nan) for side in (HOME, AWAY)}
    for row, frame in enumerate(dataset.records):
        frame_ids[row] = frame.frame_id
        periods[row] = frame.period.id
        if frame.ball_coordinates is not None:
            ball[row] = frame.ball_coordinates.x, frame.ball_coordinates.y
        for player, data in frame.players_data.items():
            if player.player_id not in slot:
                raise ValueError(f"tracking has player {player.player_id} not in the match sheet")
            side, index = slot[player.player_id]
            players[side][row, index] = data.coordinates.x, data.coordinates.y

    tracking: dict[int, TrackingSequence] = {}
    frames: dict[int, NDArray[np.int64]] = {}
    for period in np.unique(periods):
        rows = periods == period
        period_frames = frame_ids[rows]
        if np.any(np.diff(period_frames) != 1):
            raise ValueError(f"period {period}: tracking frames are not contiguous")
        tracking[int(period)] = TrackingSequence(
            timestamps=period_frames / FRAME_RATE_HZ,
            ball=ball[rows],
            home_players=players[HOME][rows],
            away_players=players[AWAY][rows],
        )
        frames[int(period)] = period_frames
    return _Tracking(ids[HOME], ids[AWAY], tracking, frames)


# --- events --------------------------------------------------------------------------


def _xy(point: Point | None) -> tuple[float, float]:
    return (_NAN, _NAN) if point is None else (float(point.x), float(point.y))


# kloppy annotates these as never None, but IDSSE leaves them empty on some events.
def _player_id(player: Player | None) -> str | None:
    return None if player is None else str(player.player_id)


def _name(result: Enum | None) -> str | None:
    return None if result is None else result.name


def _translate(event: Event) -> list[_Record]:
    """Metrica-vocabulary records for one kloppy event; [] if the event is not used.

    Mapping to the vocabulary used by ``segmentation.possessions``:
        set-piece pass or shot   SET PIECE (restart type), then the pass or shot below
        pass, complete           PASS
        pass, out of play        PASS (the following BALL OUT event closes it)
        pass, incomplete         BALL LOST
        pass, offside            BALL LOST
        shot                     SHOT
        recovery                 RECOVERY
        ball out                 BALL OUT
        foul committed           FAULT RECEIVED, credited to the fouled (other) team
        card                     CARD
    Everything else (generic ball actions, substitutions, ...) is dropped. Events with
    no team cannot be attributed, and segmentation ignores other types anyway.
    """

    team = _side(event.team)
    if team is None:
        return []
    out: list[_Record] = []
    if isinstance(event, (PassEvent, ShotEvent)):
        set_piece = event.get_qualifier_value(SetPieceQualifier)
        if set_piece is not None:
            out.append(_Record("SET PIECE", set_piece.name.replace("_", " "), team))
    if isinstance(event, PassEvent):
        if event.result in (PassResult.INCOMPLETE, PassResult.OFFSIDE):
            out.append(_Record("BALL LOST", f"PASS {event.result.name}", team))
        else:
            out.append(_Record("PASS", _name(event.result), team))
    elif isinstance(event, ShotEvent):
        out.append(_Record("SHOT", _name(event.result), team))
    elif isinstance(event, RecoveryEvent):
        out.append(_Record("RECOVERY", None, team))
    elif isinstance(event, BallOutEvent):
        out.append(_Record("BALL OUT", None, team))
    elif isinstance(event, FoulCommittedEvent):
        out.append(_Record("FAULT RECEIVED", "FOUL", AWAY if team == HOME else HOME))
    elif isinstance(event, CardEvent):
        out.append(_Record("CARD", None, team))
    return out


def _convert_events(
    events: Iterable[Event], clocks: dict[int, _PeriodClock]
) -> tuple[MetricaEvent, ...]:
    converted: list[MetricaEvent] = []
    for event in events:
        records = _translate(event)
        if not records:
            continue
        period = event.period.id
        kickoff = event.period.start_timestamp
        if not isinstance(kickoff, datetime):
            raise TypeError(f"expected an absolute period start time, got {kickoff!r}")
        start_frame = clocks[period].frame_at(kickoff + event.timestamp)
        # IDSSE passes have no receive time, so no event has an end frame (Metrica uses
        # None for instantaneous events too). The receiver and end position are kept.
        end_frame: int | None = None
        to_player: str | None = None
        end_xy = (_NAN, _NAN)
        if isinstance(event, PassEvent):
            to_player = _player_id(event.receiver_player)
            end_xy = _xy(event.receiver_coordinates)
        start_xy = _xy(event.coordinates)
        from_player = _player_id(event.player)
        for record in records:
            restart = record.type == "SET PIECE"  # instantaneous, like Metrica's
            converted.append(
                MetricaEvent(
                    team=record.team,
                    type=record.type,
                    subtype=record.subtype,
                    period=period,
                    start_frame=start_frame,
                    start_time=start_frame / FRAME_RATE_HZ,
                    end_frame=None if restart else end_frame,
                    end_time=None if restart or end_frame is None else end_frame / FRAME_RATE_HZ,
                    from_player=from_player,
                    to_player=None if restart else to_player,
                    start_x=start_xy[0],
                    start_y=start_xy[1],
                    end_x=_NAN if restart else end_xy[0],
                    end_y=_NAN if restart else end_xy[1],
                )
            )
    # Stable sort keeps SET PIECE before its pass or shot at the same frame.
    converted.sort(key=lambda e: (e.period, e.start_frame))
    return tuple(converted)


# --- public entry point --------------------------------------------------------------


def load_match(idsse_dir: Path, match_id: str) -> MetricaMatch:
    """Load one IDSSE match, e.g. ``load_match(Path("data/raw/idsse"), "DFL-MAT-J03WMX")``.

    Cached in memory per process like the Metrica loader: loading the same match again
    returns the same object (arrays read-only) until one of its files changes.
    """

    paths = _match_files(Path(idsse_dir), match_id)
    if paths is None:
        raise FileNotFoundError(f"{idsse_dir} does not have all three files for {match_id}")
    return _cache.get(paths, lambda: _parse_match(match_id, *paths))


def _parse_match(
    match_id: str, meta_path: Path, events_path: Path, positions_path: Path
) -> MetricaMatch:
    loaded = _load_tracking(meta_path, positions_path)

    starts = _period_starts(positions_path)
    if set(starts) != set(loaded.frames):
        raise ValueError(
            f"raw periods {sorted(starts)} differ from kloppy's {sorted(loaded.frames)}"
        )
    clocks = {}
    for period, (first, moment) in starts.items():
        frames = loaded.frames[period]
        if first != frames[0]:
            raise ValueError(f"period {period}: raw first frame {first} != kloppy's {frames[0]}")
        clocks[period] = _PeriodClock(first, int(frames[-1]), moment)

    dataset = sportec.load_event(
        event_data=events_path, meta_data=meta_path, coordinates="secondspectrum"
    )
    events = _convert_events(dataset.records, clocks)

    known = set(loaded.home_ids) | set(loaded.away_ids)
    unknown = {p for e in events for p in (e.from_player, e.to_player) if p and p not in known}
    if unknown:
        raise ValueError(f"events reference players not in the match sheet: {sorted(unknown)}")

    return MetricaMatch(
        match_id=match_id,
        home_player_ids=loaded.home_ids,
        away_player_ids=loaded.away_ids,
        tracking=loaded.tracking,
        frames=loaded.frames,
        events=events,
    )
