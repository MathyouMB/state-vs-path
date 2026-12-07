"""Outcome labels for situations: what happened after each situation window.

Definitions (docs/decisions.md, D6)
-----------------------------------
A situation is the first ``prefix_seconds`` of a possession; everything after its
last frame (``prefix_end_frame``) is the future we try to predict.

Ended inside the window
    If the possession's closing event (BALL LOST, BALL OUT, SHOT, FAULT RECEIVED)
    starts at or before the window's last frame, the outcome is already visible in
    the query. Such situations get no labels at all (``label_window`` returns None)
    and are left out of the evaluation.

next_action
    The possessing team's first event that starts after the window:
        PASS -> pass, SHOT -> shot, BALL LOST / BALL OUT -> loss,
        FAULT RECEIVED -> stoppage.
    With no such event, an unmarked turnover (the opponent simply took over) is a
    loss. Otherwise (the possession was cut by a restart or the period end)
    the label is undefined (None).

possession_end
    How the possession ends: SHOT -> shot, BALL LOST / unmarked turnover ->
    turnover, BALL OUT -> out_of_play, FAULT RECEIVED -> foul_won. Possessions cut
    by the next restart or the period end are undefined (None).

reaches_final_third
    Whether the ball is in the attacking third (x > FINAL_THIRD_X_M) at any observed
    frame of the continuation. Requires the window to be in canonical coordinates
    (``pitch_orientation.attacking_direction.normalize_window``): the team in possession
    attacks +x.
    This is not checked, because ``SituationWindow`` does not record orientation.
    Undefined (None) when the continuation has no observed ball position.
"""

from __future__ import annotations

import numpy as np

from soccer_situation_domain.events import (
    NextAction,
    PossessionEnd,
    SituationOutcome,
)
from soccer_situation_domain.match import EventType
from soccer_situation_domain.pitch import FINAL_THIRD_X_M

from .possessions import CLOSING_REASONS, UNMARKED_TURNOVER
from .situations import SituationWindow

NEXT_ACTIONS: dict[EventType, NextAction] = {
    EventType.PASS: NextAction.PASS,
    EventType.SHOT: NextAction.SHOT,
    EventType.BALL_LOST: NextAction.LOSS,
    EventType.BALL_OUT: NextAction.LOSS,
    EventType.FAULT_RECEIVED: NextAction.STOPPAGE,
}

POSSESSION_ENDS: dict[str, PossessionEnd] = {  # keyed by PossessionSegment.end_reason
    EventType.SHOT.value: PossessionEnd.SHOT,
    EventType.BALL_LOST.value: PossessionEnd.TURNOVER,
    UNMARKED_TURNOVER: PossessionEnd.TURNOVER,
    EventType.BALL_OUT.value: PossessionEnd.OUT_OF_PLAY,
    EventType.FAULT_RECEIVED.value: PossessionEnd.FOUL_WON,
}


def ended_inside_window(window: SituationWindow) -> bool:
    """True if the possession's closing event starts within the situation window."""

    segment = window.segment
    if segment.end_reason not in CLOSING_REASONS:
        return False
    closing = segment.events[-1]
    return closing.start_frame <= window.prefix_end_frame


def next_action(window: SituationWindow) -> NextAction | None:
    for event in window.segment.events:
        if event.start_frame > window.prefix_end_frame and event.type in NEXT_ACTIONS:
            return NEXT_ACTIONS[event.type]
    if window.segment.end_reason == UNMARKED_TURNOVER:
        return NextAction.LOSS
    return None


def possession_end(window: SituationWindow) -> PossessionEnd | None:
    return POSSESSION_ENDS.get(window.segment.end_reason)


def reaches_final_third(window: SituationWindow) -> bool | None:
    ball_x = window.continuation.ball[:, 0]
    observed = ball_x[~np.isnan(ball_x)]
    if observed.size == 0:
        return None
    return bool((observed > FINAL_THIRD_X_M).any())


def label_window(window: SituationWindow) -> SituationOutcome | None:
    """All labels for one (oriented) window, or None if it ended inside the window."""

    if ended_inside_window(window):
        return None
    return SituationOutcome(
        next_action=next_action(window),
        possession_end=possession_end(window),
        reaches_final_third=reaches_final_third(window),
    )
