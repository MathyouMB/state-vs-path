"""Load IDSSE matches (DFL/Sportec XML) into the shared domain types.

IDSSE (Bassek et al., 2025) has 7 Bundesliga / 2. Bundesliga matches. Each match is
three files in one directory, named by its DFL match ID (e.g. ``DFL-MAT-J03WMX``):

    DFL_02_01_matchinformation_<competition>_<match>.xml          teams, players, pitch
    DFL_03_02_events_raw_<competition>_<match>.xml                annotated events
    DFL_04_03_positions_raw_observed_<competition>_<match>.xml    25 Hz optical tracking

Output types
------------
``soccer_situation_domain.match.Match``, the type every loader returns. Events are
translated into the shared ``EventType`` vocabulary (see ``_translate``).

Parsing
-------
Tracking and events are both parsed by kloppy (``kloppy.sportec``). Tracking positions
were checked against the raw XML and match exactly.

Coordinates: centre origin, metres, x along the pitch, y pointing up, the same as the
Metrica loader. The tracking files already use this (kloppy's "sportec" tracking
system). Events keep no positions.

Time and frames: tracking frames carry DFL frame numbers (``N``, 25 Hz; period 1
starts at 10000, period 2 at 100000), so ``timestamps = N / 25``. Events are aligned
to tracking on absolute wall-clock time: each period's first tracking frame has an
absolute time ``T`` in the raw XML, and kloppy gives each event's absolute time. An
event's frame is the period's first frame plus the elapsed seconds times 25, clipped
to the period.

Known limitation: IDSSE's raw events are annotated far less precisely than Metrica's
(docs/decisions.md, D2). Event times are good to roughly a second, which is enough for
possession segmentation.

Players: every player in the match sheet has a slot; positions are NaN while a player
is not on the pitch. The ball is present in every frame, including dead-ball frames
(Metrica leaves the ball NaN when it is not tracked).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from kloppy import sportec
from kloppy.domain import (
    BallOutEvent,
    CardEvent,
    Event,
    FoulCommittedEvent,
    Frame,
    Ground,
    PassEvent,
    PassResult,
    Player,
    RecoveryEvent,
    SetPieceQualifier,
    ShotEvent,
    Team,
)
from numpy.typing import NDArray

from soccer_situation_domain import (
    AWAY,
    FRAME_RATE_HZ,
    HOME,
    EventType,
    Match,
    MatchEvent,
    TrackingSequence,
)

from .match_cache import MatchCache

_SECTIONS = {"firstHalf": 1, "secondHalf": 2}
_FRAMESET_HEAD = re.compile(
    rb'<FrameSet [^>]*?GameSection="(\w+)"[^>]*>\s*<Frame N="(\d+)" T="([^"]+)"'
)

_cache: MatchCache[Match] = MatchCache()


@dataclass(frozen=True)
class PeriodClock:
    """A period's first and last tracking frame, and the absolute time of the first."""

    first_frame: int
    last_frame: int
    start: datetime

    def frame_at(self, moment: datetime) -> int:
        frame = self.first_frame + round((moment - self.start).total_seconds() * FRAME_RATE_HZ)
        return min(max(frame, self.first_frame), self.last_frame)


@dataclass(frozen=True)
class _Record:
    """One shared-vocabulary event produced from a kloppy event."""

    type: EventType
    team: str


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

    match_ids = {
        path.stem.rsplit("_", 1)[-1]
        for path in Path(idsse_dir).glob("DFL_04_03_positions_raw_observed_*.xml")
    }
    return sorted(
        match_id for match_id in match_ids if _match_files(Path(idsse_dir), match_id) is not None
    )


def period_starts(positions_path: Path) -> dict[int, tuple[int, datetime]]:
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


def _side(team: Team | None) -> str | None:
    if team is None:
        return None
    return HOME if team.ground == Ground.HOME else AWAY


@dataclass(frozen=True)
class _Tracking:
    tracking: dict[int, TrackingSequence]
    frames: dict[int, NDArray[np.int64]]


def _load_tracking(meta_path: Path, positions_path: Path) -> _Tracking:
    dataset = sportec.load_tracking(
        meta_data=meta_path, raw_data=positions_path, coordinates="sportec", only_alive=False
    )
    teams = {_side(team): team for team in dataset.metadata.teams}
    if set(teams) != {HOME, AWAY}:
        raise ValueError(f"{meta_path.name}: expected a home and an away team, got {set(teams)}")

    squads = {side: teams[side].players for side in (HOME, AWAY)}
    frame_ids, periods, ball, players = _read_frames(dataset.records, squads)
    return _split_periods(frame_ids, periods, ball, players)


def _read_frames(
    frames: Sequence[Frame], squads: Mapping[str, Sequence[Player]]
) -> tuple[
    NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], dict[str, NDArray[np.float64]]
]:
    """Each frame's ID and period, and the ball and each side's players at it, in ``squads``
    order, NaN where missing; a ValueError for a player not on the match sheet."""

    slot = {
        player.player_id: (side, index)
        for side in (HOME, AWAY)
        for index, player in enumerate(squads[side])
    }

    frame_count = len(frames)
    frame_ids = np.empty(frame_count, dtype=np.int64)
    periods = np.empty(frame_count, dtype=np.int64)
    ball = np.full((frame_count, 2), np.nan)
    players = {side: np.full((frame_count, len(squads[side]), 2), np.nan) for side in (HOME, AWAY)}
    for row, frame in enumerate(frames):
        frame_ids[row] = frame.frame_id
        periods[row] = frame.period.id
        if frame.ball_coordinates is not None:
            ball[row] = frame.ball_coordinates.x, frame.ball_coordinates.y

        for player, data in frame.players_data.items():
            if player.player_id not in slot:
                raise ValueError(f"tracking has player {player.player_id} not in the match sheet")
            side, index = slot[player.player_id]
            players[side][row, index] = data.coordinates.x, data.coordinates.y

    return frame_ids, periods, ball, players


def _split_periods(
    frame_ids: NDArray[np.int64],
    periods: NDArray[np.int64],
    ball: NDArray[np.float64],
    players: Mapping[str, NDArray[np.float64]],
) -> _Tracking:
    """Each period's tracking and frame IDs; a ValueError if a period's frames are not
    contiguous."""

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

    return _Tracking(tracking, frames)


def _translate(event: Event) -> list[_Record]:
    """Shared-vocabulary records for one kloppy event; [] if the event is not used.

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

    records: list[_Record] = []
    if isinstance(event, (PassEvent, ShotEvent)):
        set_piece = event.get_qualifier_value(SetPieceQualifier)
        if set_piece is not None:
            records.append(_Record(EventType.SET_PIECE, team))

    if isinstance(event, PassEvent):
        if event.result in (PassResult.INCOMPLETE, PassResult.OFFSIDE):
            records.append(_Record(EventType.BALL_LOST, team))
        else:
            records.append(_Record(EventType.PASS, team))
    elif isinstance(event, ShotEvent):
        records.append(_Record(EventType.SHOT, team))
    elif isinstance(event, RecoveryEvent):
        records.append(_Record(EventType.RECOVERY, team))
    elif isinstance(event, BallOutEvent):
        records.append(_Record(EventType.BALL_OUT, team))
    elif isinstance(event, FoulCommittedEvent):
        records.append(_Record(EventType.FAULT_RECEIVED, AWAY if team == HOME else HOME))
    elif isinstance(event, CardEvent):
        records.append(_Record(EventType.CARD, team))

    return records


def _convert_events(
    events: Iterable[Event], clocks: dict[int, PeriodClock]
) -> tuple[MatchEvent, ...]:
    converted: list[MatchEvent] = []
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
        # None for instantaneous events too).
        converted.extend(
            MatchEvent(
                team=record.team,
                type=record.type,
                period=period,
                start_frame=start_frame,
                end_frame=None,
            )
            for record in records
        )

    # Stable sort keeps SET PIECE before its pass or shot at the same frame.
    converted.sort(key=lambda event: (event.period, event.start_frame))
    return tuple(converted)


def load_match(idsse_dir: Path, match_id: str) -> Match:
    """Load one IDSSE match, e.g. ``load_match(Path("data/raw/idsse"), "DFL-MAT-J03WMX")``.

    Cached in memory per process like the Metrica loader: loading the same match again
    returns the same object (arrays read-only) until one of its files changes.
    """

    paths = _match_files(Path(idsse_dir), match_id)
    if paths is None:
        raise FileNotFoundError(f"{idsse_dir} does not have all three files for {match_id}")

    return _cache.get(paths, lambda: _parse_match(match_id, *paths))


def _parse_match(match_id: str, meta_path: Path, events_path: Path, positions_path: Path) -> Match:
    loaded = _load_tracking(meta_path, positions_path)

    starts = period_starts(positions_path)
    if set(starts) != set(loaded.frames):
        raise ValueError(
            f"raw periods {sorted(starts)} differ from kloppy's {sorted(loaded.frames)}"
        )

    clocks = {}
    for period, (first, moment) in starts.items():
        frames = loaded.frames[period]
        if first != frames[0]:
            raise ValueError(f"period {period}: raw first frame {first} != kloppy's {frames[0]}")
        clocks[period] = PeriodClock(first, int(frames[-1]), moment)

    dataset = sportec.load_event(event_data=events_path, meta_data=meta_path)
    return Match(
        match_id=match_id,
        tracking=loaded.tracking,
        frames=loaded.frames,
        events=_convert_events(dataset.records, clocks),
    )
