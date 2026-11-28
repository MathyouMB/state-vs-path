"""Precedent searches as plain data, for JSON: the live browser's API and
``stratalign search --json``.
"""

from __future__ import annotations

from typing import Any

from soccer_situation_domain.events import SituationOutcome

from .live_match import PREFIX_FRAMES, LiveQuery, NoQuery
from .search import MethodSearch


def outcome_dict(outcome: SituationOutcome | None) -> dict[str, str | bool | None] | None:
    """A situation's labels by target name, or None for no labels."""

    if outcome is None:
        return None
    return {
        "next_action": None if outcome.next_action is None else outcome.next_action.value,
        "possession_end": None if outcome.possession_end is None else outcome.possession_end.value,
        "final_third": (
            None
            if outcome.reaches_final_third is None
            else ("yes" if outcome.reaches_final_third else "no")
        ),
    }


def query_dict(query: LiveQuery | NoQuery) -> dict[str, Any]:
    """What a query is, without its tracking."""

    if isinstance(query, NoQuery):
        return {
            "searchable": False,
            "reason": query.reason,
            "possession_id": query.possession_id,
            "start_row": query.start_row,
            "frames": query.frames,
        }
    return {
        "searchable": True,
        "possession_id": query.possession_id,
        "team": query.team,
        "period": query.period,
        "start_row": query.start_row,
        "end_row": query.end_row,
        "frames": query.frames,
        "prefix_frames": PREFIX_FRAMES,
        "complete": query.complete,
        "corpus_key": list(query.corpus_key),
    }


def result_dict(result: MethodSearch) -> dict[str, Any]:
    """One distance's answer: its precedents, forecasts and how much work it took."""

    return {
        "method": result.method,
        "frames": result.frames,
        "error": result.error,
        "candidates": result.candidates,
        "scored": result.scored,
        "ms": round(1000 * result.seconds, 2),
        "forecasts": [
            {
                "target": f.target,
                "classes": list(f.classes),
                "probabilities": list(f.probabilities),
                "base_rate": list(f.base_rate),
                "labelled": f.labelled,
            }
            for f in result.forecasts
        ],
        "precedents": [
            {
                "match_id": p.key[0],
                "id": p.key[1],
                "dataset": p.dataset,
                "period": p.period,
                "start_row": p.start_row,
                "distance": p.distance,
                "outcome": outcome_dict(p.outcome),
            }
            for p in result.precedents
        ],
    }
