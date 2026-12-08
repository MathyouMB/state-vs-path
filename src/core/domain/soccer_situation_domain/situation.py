from dataclasses import dataclass

from .match import MatchEvent
from .tracking import TrackingSequence

PREFIX_SECONDS = 5.0  # how much of a possession's start is a situation, by default (D6, D40)


@dataclass(frozen=True)
class Possession:
    id: str
    match_id: str
    period: int
    team_id: str
    tracking: TrackingSequence


@dataclass(frozen=True)
class PossessionSegment:
    """A Possession plus how it was derived. Frames are inclusive, as in Match.frames."""

    possession: Possession
    start_frame: int
    end_frame: int
    events: tuple[MatchEvent, ...]
    start_reason: str  # "SET PIECE" | "RECOVERY" | "inferred"
    end_reason: str  # closing event type | "unmarked_turnover" | "next_restart" | "period_end"


@dataclass(frozen=True)
class Situation:
    id: str
    match_id: str
    period: int
    tracking: TrackingSequence


@dataclass(frozen=True)
class SituationWindow:
    """An observation prefix (the Situation) and what followed it in the same possession."""

    situation: Situation
    continuation: TrackingSequence
    segment: PossessionSegment
    prefix_start_frame: int
    prefix_end_frame: int  # inclusive


SituationKey = tuple[str, str]  # (match_id, situation id)


def situation_key(situation: Situation) -> SituationKey:
    """A situation's key: its match and its id, which together are unique in a corpus."""

    return (situation.match_id, situation.id)
