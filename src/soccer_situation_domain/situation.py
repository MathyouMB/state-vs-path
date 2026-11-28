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
    match_id: str
    period: int
    tracking: TrackingSequence


SituationKey = tuple[str, str]  # (match_id, situation id)


def situation_key(situation: Situation) -> SituationKey:
    """A situation's key: its match and its id, which together are unique in a corpus."""

    return (situation.match_id, situation.id)
