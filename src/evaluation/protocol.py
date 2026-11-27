"""Leave-one-match-out evaluation of precedent retrieval (docs/decisions.md, D6).

Every situation is a query in turn. Its precedents are searched for only among
situations from *other* matches, and the base rate it is compared against is also
computed from other matches only. Nothing from the query's own match ever informs
its forecast, so every forecast is a held-out forecast (Section 9, "independence
hygiene").

Steps
-----
1. ``cross_match_rankings``: for each situation, its nearest situations from other
   matches under one distance function (the expensive step; run once per distance).
   A distance learned from data (the play2vec baseline) uses ``per_fold_rankings``
   instead, which refits it for each held-out match on the other matches only.
2. ``precedent_forecasts`` / ``base_rate_forecasts``: for one target and one k, the
   forecast for every query whose label is defined.
3. ``evaluation.scoring``: score the forecasts.

A target's ``labels`` map must cover exactly the situations being evaluated: the
base rate is computed from it, and queries or neighbours whose label is None are
skipped for that target.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.base import DistanceFunction
from nearest_neighbor_retrieval_algorithms.base import Retriever
from soccer_situation_domain.situation import Situation

from .prediction import DEFAULT_PRIOR_STRENGTH, base_rate, precedent_distribution

Key = tuple[str, str]  # (match_id, situation_id)
Rankings = dict[Key, tuple[Key, ...]]  # nearest first; other matches only


def key_of(situation: Situation) -> Key:
    return (situation.match_id, situation.id)


@dataclass(frozen=True)
class Target:
    """One outcome to forecast: its class names and each situation's class index."""

    name: str
    classes: tuple[str, ...]
    labels: Mapping[Key, int | None]

    def __post_init__(self) -> None:
        if len(self.classes) < 2:
            raise ValueError(f"{self.name}: need at least two classes")
        bad = [
            k for k, v in self.labels.items() if v is not None and not 0 <= v < len(self.classes)
        ]
        if bad:
            raise ValueError(f"{self.name}: labels out of range for {bad[:3]}")


@dataclass(frozen=True)
class Forecasts:
    """Forecasts for one target: row i is the forecast for ``keys[i]``, which had outcome ``y[i]``."""

    keys: tuple[Key, ...]
    probs: NDArray[np.float64]  # (n, C)
    y: NDArray[np.int64]  # (n,)


def cross_match_rankings(
    situations: Sequence[Situation],
    distance: DistanceFunction,
    retriever: Retriever,
    max_neighbours: int,
    progress: Callable[[int, int], None] | None = None,
) -> Rankings:
    """Each situation's ``max_neighbours`` nearest situations from other matches."""

    rankings: Rankings = {}
    for done, query in enumerate(situations):
        corpus = [s for s in situations if s.match_id != query.match_id]
        if not corpus:
            raise ValueError(f"no other-match situations for {key_of(query)}: need >= 2 matches")
        found = retriever.search(query, corpus, distance, k=min(max_neighbours, len(corpus)))
        rankings[key_of(query)] = tuple(key_of(r.situation) for r in found)
        if progress is not None:
            progress(done + 1, len(situations))
    return rankings


def per_fold_rankings(
    situations: Sequence[Situation],
    fit: Callable[[Sequence[Situation]], DistanceFunction],
    retriever: Retriever,
    max_neighbours: int,
    progress: Callable[[int, int], None] | None = None,
) -> Rankings:
    """Like ``cross_match_rankings``, for a distance that is learned from data.

    For each match in turn, ``fit`` is called on the situations of every *other* match,
    and the resulting distance ranks that match's situations against those same other
    matches. So the held-out match never informs the distance used for its queries.
    """

    matches = sorted({s.match_id for s in situations})
    if len(matches) < 2:
        raise ValueError("per-fold rankings need >= 2 matches")
    rankings: Rankings = {}
    done = 0
    for held_out in matches:
        training = [s for s in situations if s.match_id != held_out]
        distance = fit(training)
        for query in (s for s in situations if s.match_id == held_out):
            found = retriever.search(
                query, training, distance, k=min(max_neighbours, len(training))
            )
            rankings[key_of(query)] = tuple(key_of(r.situation) for r in found)
            done += 1
            if progress is not None:
                progress(done, len(situations))
    return {key_of(s): rankings[key_of(s)] for s in situations}  # input order


def _training_labels(target: Target, held_out_match: str) -> NDArray[np.int64]:
    return np.array(
        [v for (match, _), v in target.labels.items() if match != held_out_match and v is not None],
        dtype=np.int64,
    )


def _queries(target: Target, keys: Sequence[Key]) -> list[Key]:
    return [k for k in keys if target.labels.get(k) is not None]


def base_rate_forecasts(target: Target, keys: Sequence[Key]) -> Forecasts:
    """Forecast every labelled query with the class frequencies of the other matches."""

    queries = _queries(target, keys)
    rates: dict[str, NDArray[np.float64]] = {}
    rows = []
    for match, _ in queries:
        if match not in rates:
            rates[match] = base_rate(_training_labels(target, match), len(target.classes))
        rows.append(rates[match])
    return _forecasts(target, queries, rows)


def precedent_forecasts(
    target: Target,
    rankings: Rankings,
    k: int,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
) -> Forecasts:
    """Forecast every labelled query from the outcomes of its k nearest labelled precedents."""

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    queries = _queries(target, list(rankings))
    priors: dict[str, NDArray[np.float64]] = {}
    rows = []
    for query in queries:
        match = query[0]
        if match not in priors:
            priors[match] = base_rate(_training_labels(target, match), len(target.classes))
        labelled = [target.labels.get(n) for n in rankings[query]]
        neighbours = [v for v in labelled if v is not None][:k]
        if len(neighbours) < k:
            raise ValueError(
                f"{target.name}: only {len(neighbours)} labelled precedents for {query}, need {k}; "
                "rank more neighbours"
            )
        rows.append(
            precedent_distribution(
                np.array(neighbours, dtype=np.int64), priors[match], prior_strength
            )
        )
    return _forecasts(target, queries, rows)


def _forecasts(target: Target, queries: list[Key], rows: list[NDArray[np.float64]]) -> Forecasts:
    probs = np.array(rows, dtype=np.float64).reshape(len(queries), len(target.classes))
    y = np.array([target.labels[q] for q in queries], dtype=np.int64)
    return Forecasts(keys=tuple(queries), probs=probs, y=y)
