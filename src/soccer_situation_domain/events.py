from dataclasses import dataclass
from enum import Enum


# TODO: these are hypothetical and may not be the right set of actions or outcomes
class ActionType(Enum):
    PASS = "pass"
    SHOT = "shot"
    DRIBBLE = "dribble"
    OTHER = "other"


class PossessionOutcome(Enum):
    SHOT = "shot"
    TURNOVER = "turnover"
    OTHER = "other"


@dataclass(frozen=True)
class Event:
    timestamp: float
    team_id: str
    action: ActionType


@dataclass(frozen=True)
class SituationOutcome:
    situation_id: str
    next_action: ActionType
    possession_outcome: PossessionOutcome
