"""The outcomes the evaluation forecasts (docs/decisions.md, D6), as ``Target``s.

    next_action      pass, shot, loss, stoppage: the possessing team's next event
    possession_end   shot, turnover, out_of_play, foul_won
    final_third      no, yes: does the ball reach the attacking third before the end

A situation whose label is undefined for one target is skipped for that target only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from soccer_situation_domain.events import NextAction, PossessionEnd, SituationOutcome
from soccer_situation_domain.situation import SituationKey

from .protocol import Target

TARGET_NAMES = ("next_action", "possession_end", "final_third")


def _index(value: object, options: Sequence[object]) -> int | None:
    return None if value is None else options.index(value)


def targets(
    outcomes: Mapping[SituationKey, SituationOutcome], names: Sequence[str] = TARGET_NAMES
) -> list[Target]:
    """The chosen targets, in ``TARGET_NAMES`` order, labelled from ``outcomes``."""

    unknown = [name for name in names if name not in TARGET_NAMES]
    if unknown:
        raise ValueError(f"unknown targets {unknown}; choose from {TARGET_NAMES}")
    actions, ends = list(NextAction), list(PossessionEnd)
    built = {
        "next_action": Target(
            "next_action",
            tuple(action.value for action in actions),
            {key: _index(outcome.next_action, actions) for key, outcome in outcomes.items()},
        ),
        "possession_end": Target(
            "possession_end",
            tuple(end.value for end in ends),
            {key: _index(outcome.possession_end, ends) for key, outcome in outcomes.items()},
        ),
        "final_third": Target(
            "final_third",
            ("no", "yes"),
            {
                key: _index(outcome.reaches_final_third, [False, True])
                for key, outcome in outcomes.items()
            },
        ),
    }
    return [built[name] for name in TARGET_NAMES if name in names]
