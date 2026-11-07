from dataclasses import dataclass

from .tracking import TrackingSequence


@dataclass(frozen=True)
class Possession:
    id: str
    match_id: str
    period: int
    team_id: str
    tracking: TrackingSequence


@dataclass(frozen=True)
class Situation:
    id: str
    possession_id: str
    match_id: str
    period: int

    tracking: TrackingSequence
