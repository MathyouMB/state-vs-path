"""Outcome labels: what happened after a situation, for scoring precedent retrieval.

Definitions are recorded in docs/decisions.md (D6). Provider-specific code maps raw
events onto these classes; nothing here knows about any provider's event names.
"""

from dataclasses import dataclass
from enum import Enum

# The attacking third starts this far beyond halfway, in canonical coordinates where
# the team in possession attacks toward +x on a 105 m pitch (105 / 6 = 17.5 m).
FINAL_THIRD_X_M = 17.5


class NextAction(Enum):
    """The possessing team's first action after the situation window."""

    PASS = "pass"
    SHOT = "shot"
    LOSS = "loss"  # ball lost, ball out of play, or an unmarked turnover
    STOPPAGE = "stoppage"  # a foul won: play stops with the team keeping the ball


class PossessionEnd(Enum):
    """How the possession containing the situation ends."""

    SHOT = "shot"
    TURNOVER = "turnover"
    OUT_OF_PLAY = "out_of_play"
    FOUL_WON = "foul_won"


@dataclass(frozen=True)
class SituationOutcome:
    """Labels for one situation; None where a label is undefined for it.

    reaches_final_third: whether the ball is in the attacking third at any observed
    frame after the situation window, before the possession ends.
    """

    next_action: NextAction | None
    possession_end: PossessionEnd | None
    reaches_final_third: bool | None
