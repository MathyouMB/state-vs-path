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

    unknown = [n for n in names if n not in TARGET_NAMES]
    if unknown:
        raise ValueError(f"unknown targets {unknown}; choose from {TARGET_NAMES}")
    actions, ends = list(NextAction), list(PossessionEnd)
    built = {
        "next_action": Target(
            "next_action",
            tuple(a.value for a in actions),
            {k: _index(o.next_action, actions) for k, o in outcomes.items()},
        ),
        "possession_end": Target(
            "possession_end",
            tuple(e.value for e in ends),
            {k: _index(o.possession_end, ends) for k, o in outcomes.items()},
        ),
        "final_third": Target(
            "final_third",
            ("no", "yes"),
            {k: _index(o.reaches_final_third, [False, True]) for k, o in outcomes.items()},
        ),
    }
    return [built[n] for n in TARGET_NAMES if n in names]
