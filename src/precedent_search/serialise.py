"""Precedent searches as plain data, for JSON: the live browser's API and
``stratalign search --json``.
"""

from __future__ import annotations

from typing import Any

from soccer_situation_domain.events import SituationOutcome

from .live_match import PREFIX_FRAMES, LiveQuery, NoQuery
from .search import Forecast, MethodSearch, Precedent


def outcome_dict(outcome: SituationOutcome | None) -> dict[str, str | bool | None] | None:
    """A situation's labels by target name, or None for no labels."""

    if outcome is None:
        return None
    return {
        "next_action": None if outcome.next_action is None else outcome.next_action.value,
        "possession_end": None if outcome.possession_end is None else outcome.possession_end.value,
        "final_third": _yes_or_no(outcome.reaches_final_third),
    }


def _yes_or_no(answer: bool | None) -> str | None:
    if answer is None:
        return None
    return "yes" if answer else "no"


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
        "forecasts": [_forecast_dict(forecast) for forecast in result.forecasts],
        "precedents": [_precedent_dict(precedent) for precedent in result.precedents],
    }


def _forecast_dict(forecast: Forecast) -> dict[str, Any]:
    return {
        "target": forecast.target,
        "classes": list(forecast.classes),
        "probabilities": list(forecast.probabilities),
        "base_rate": list(forecast.base_rate),
        "labelled": forecast.labelled,
    }


def _precedent_dict(precedent: Precedent) -> dict[str, Any]:
    match_id, situation_id = precedent.key
    return {
        "match_id": match_id,
        "id": situation_id,
        "dataset": precedent.dataset,
        "period": precedent.period,
        "start_row": precedent.start_row,
        "distance": precedent.distance,
        "outcome": outcome_dict(precedent.outcome),
    }
