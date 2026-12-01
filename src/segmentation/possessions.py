"""Rule-based possession segmentation of a loaded Match.

Possession rules
----------------
Derived from Metrica's event definitions (data/raw/metrica/documentation): a player
keeps possession until another player takes over, a shot is deflected, the ball goes
out of play, or the referee stops play. Events are processed in order within each
period; nothing ever spans a period boundary.

    opens a possession      SET PIECE (restart), RECOVERY (ball won / dead-ball restart)
    continues it            PASS
    closes it               BALL LOST, BALL OUT, SHOT, FAULT RECEIVED (play stops)
    ignored                 CHALLENGE (two-sided duel record), CARD

When a possession-relevant event belongs to a different team than the open possession
with no closing event in between, the open possession is closed ("unmarked_turnover")
and a new one opened ("inferred"). A PASS/SHOT/... with nothing open also opens one
("inferred"). These cases are kept but labelled so they can be filtered.

Metrica sometimes records the winner's RECOVERY up to ~1 s before the loser's BALL
LOST for the same turnover. Such a BALL LOST closes the previous possession instead of
opening a new one.

Frame span: from the first event's start frame to the closing event's end frame
(start frame when it has none), clipped so possessions never overlap.

Limitations
-----------
- Event annotation, not ground truth: carries between events are assumed to stay with
  the possessing team; short loose-ball phases are absorbed into a neighbour.
- Metrica has no ball-in-play flag. Dead-ball time before a restart is excluded only
  because possessions start at the restart event.
- Event frames are annotated, so boundaries are accurate to the annotation (a few frames).
"""

from __future__ import annotations

from dataclasses import dataclass

from soccer_situation_domain.match import EventType, Match, MatchEvent
from soccer_situation_domain.situation import Possession
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

OPENING_TYPES = frozenset({EventType.SET_PIECE, EventType.RECOVERY})
CONTINUING_TYPES = frozenset({EventType.PASS})
CLOSING_TYPES = frozenset(
    {EventType.BALL_LOST, EventType.BALL_OUT, EventType.SHOT, EventType.FAULT_RECEIVED}
)
IGNORED_TYPES = frozenset({EventType.CHALLENGE, EventType.CARD})
# A possession's end_reason is its closing event's type, written as EventType.value.
CLOSING_REASONS = frozenset(event_type.value for event_type in CLOSING_TYPES)
# The end_reason of a possession the other team took over without a closing event.
UNMARKED_TURNOVER = "unmarked_turnover"

LATE_TURNOVER_FRAMES = round(1.0 / FRAME_SECONDS)  # 1 s


@dataclass(frozen=True)
class PossessionSegment:
    """A Possession plus how it was derived. Frames are inclusive, as in Match.frames."""

    possession: Possession
    start_frame: int
    end_frame: int
    events: tuple[MatchEvent, ...]
    start_reason: str  # "SET PIECE" | "RECOVERY" | "inferred"
    end_reason: str  # closing event type | "unmarked_turnover" | "next_restart" | "period_end"


def slice_tracking(tracking: TrackingSequence, start: int, stop: int) -> TrackingSequence:
    """Rows [start, stop) of a tracking sequence (views, no copy)."""

    return TrackingSequence(
        timestamps=tracking.timestamps[start:stop],
        ball=tracking.ball[start:stop],
        home_players=tracking.home_players[start:stop],
        away_players=tracking.away_players[start:stop],
    )


@dataclass
class _Open:
    team: str
    start_reason: str
    events: list[MatchEvent]


def _event_end(event: MatchEvent) -> int:
    return event.end_frame if event.end_frame is not None else event.start_frame


def _is_late_turnover_record(
    event: MatchEvent, current: _Open | None, closed: list[tuple[_Open, str]]
) -> bool:
    """BALL LOST recorded just after the opponent's RECOVERY for the same turnover.

    Metrica sometimes lists the winner's RECOVERY a few frames before the loser's
    BALL LOST. Without this check that BALL LOST would open a spurious possession.
    """

    return (
        event.type == EventType.BALL_LOST
        and current is not None
        and current.team != event.team
        and current.start_reason == EventType.RECOVERY.value
        and len(current.events) == 1
        and event.start_frame - current.events[0].start_frame <= LATE_TURNOVER_FRAMES
        and bool(closed)
        and closed[-1][0].team == event.team
    )


def _segment_period(events: list[MatchEvent]) -> list[tuple[_Open, str]]:
    """Group one period's events into (open possession, end_reason) pairs."""

    closed: list[tuple[_Open, str]] = []
    current: _Open | None = None

    def close(reason: str) -> None:
        nonlocal current
        if current is not None:
            closed.append((current, reason))
            current = None

    for event in events:
        if event.type in IGNORED_TYPES:
            continue
        if event.type in OPENING_TYPES:
            close("next_restart" if event.type == EventType.SET_PIECE else UNMARKED_TURNOVER)
            current = _Open(event.team, event.type.value, [event])
            continue
        if event.type not in CONTINUING_TYPES | CLOSING_TYPES:
            continue  # unknown type: never let it decide possession
        if _is_late_turnover_record(event, current, closed):
            previous, _ = closed[-1]
            previous.events.append(event)
            closed[-1] = (previous, event.type.value)
            continue
        if current is not None and current.team != event.team:
            close(UNMARKED_TURNOVER)
        if current is None:
            current = _Open(event.team, "inferred", [])
        current.events.append(event)
        if event.type in CLOSING_TYPES:
            close(event.type.value)
    close("period_end")
    return closed


def segment_possessions(match: Match) -> list[PossessionSegment]:
    """Split a match into possessions, period by period."""

    segments: list[PossessionSegment] = []
    for period, period_tracking in match.tracking.items():
        frames = match.frames[period]
        first_frame, last_frame = int(frames[0]), int(frames[-1])
        period_events = [event for event in match.events if event.period == period]
        groups = _segment_period(period_events)

        for index, (group, end_reason) in enumerate(groups):
            start = max(group.events[0].start_frame, first_frame)
            end = max(_event_end(event) for event in group.events)
            if index + 1 < len(groups):
                next_group, _ = groups[index + 1]
                end = min(end, next_group.events[0].start_frame - 1)
            end = min(end, last_frame)
            if end < start:
                continue  # zero-length after clipping (simultaneous events)

            possession_id = f"{match.match_id}-P{period}-{len(segments):04d}"
            tracking = slice_tracking(period_tracking, start - first_frame, end - first_frame + 1)
            segments.append(
                PossessionSegment(
                    possession=Possession(
                        id=possession_id,
                        match_id=match.match_id,
                        period=period,
                        team_id=group.team,
                        tracking=tracking,
                    ),
                    start_frame=start,
                    end_frame=end,
                    events=tuple(group.events),
                    start_reason=group.start_reason,
                    end_reason=end_reason,
                )
            )
    return segments
