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
3. ``evaluation.forecasting.scoring``: score the forecasts.

A target's ``labels`` map must cover exactly the situations being evaluated: the
base rate is computed from it, and queries or neighbours whose label is None are
skipped for that target.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.base import DistanceFunction
from nearest_neighbor_retrieval_algorithms.base import Retriever
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

from .forecasting.prediction import DEFAULT_PRIOR_STRENGTH, base_rate, precedent_distribution

Ranking = tuple[SituationKey, ...]  # one query's neighbours: nearest first, other matches only
Rankings = dict[SituationKey, Ranking]

# Queries are sent to workers in batches, several per worker so that the load evens out.
BATCHES_PER_WORKER = 8


@dataclass(frozen=True)
class Target:
    """One outcome to forecast: its class names and each situation's class index."""

    name: str
    classes: tuple[str, ...]
    labels: Mapping[SituationKey, int | None]

    def __post_init__(self) -> None:
        if len(self.classes) < 2:
            raise ValueError(f"{self.name}: need at least two classes")
        out_of_range = [
            key
            for key, label in self.labels.items()
            if label is not None and not 0 <= label < len(self.classes)
        ]
        if out_of_range:
            raise ValueError(f"{self.name}: labels out of range for {out_of_range[:3]}")


@dataclass(frozen=True)
class Forecasts:
    """Forecasts for one target: row i is the forecast for ``keys[i]``, which had outcome ``y[i]``."""

    keys: tuple[SituationKey, ...]
    probs: NDArray[np.float64]  # (n, C)
    y: NDArray[np.int64]  # (n,)


def _nearest_keys(
    query: Situation,
    corpus: Sequence[Situation],
    distance: DistanceFunction,
    retriever: Retriever,
    max_neighbours: int,
) -> Ranking:
    """The query's nearest situations in ``corpus``: ``max_neighbours``, or all if it has fewer."""

    found = retriever.search(query, corpus, distance, k=min(max_neighbours, len(corpus)))
    return tuple(situation_key(result.situation) for result in found)


def _rank_one(
    query: Situation,
    situations: Sequence[Situation],
    distance: DistanceFunction,
    retriever: Retriever,
    max_neighbours: int,
) -> Ranking:
    corpus = [situation for situation in situations if situation.match_id != query.match_id]
    if not corpus:
        raise ValueError(f"no other-match situations for {situation_key(query)}: need >= 2 matches")
    return _nearest_keys(query, corpus, distance, retriever, max_neighbours)


# Per-process state for parallel ranking: sent once to each worker, not with every query.
_WorkerState = tuple[Sequence[Situation], DistanceFunction, Retriever, int]
_worker: dict[str, _WorkerState] = {}


def _init_worker(
    situations: Sequence[Situation],
    distance: DistanceFunction,
    retriever: Retriever,
    max_neighbours: int,
) -> None:
    _worker["state"] = (situations, distance, retriever, max_neighbours)


def _rank_indices(indices: Sequence[int]) -> list[tuple[int, Ranking]]:
    if "state" not in _worker:
        raise RuntimeError("worker was not initialised")
    situations, distance, retriever, max_neighbours = _worker["state"]
    return [
        (i, _rank_one(situations[i], situations, distance, retriever, max_neighbours))
        for i in indices
    ]


def cross_match_rankings(
    situations: Sequence[Situation],
    distance: DistanceFunction,
    retriever: Retriever,
    max_neighbours: int,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 1,
) -> Rankings:
    """Each situation's ``max_neighbours`` nearest situations from other matches.

    ``workers > 1`` ranks queries in that many processes. Each query's ranking is
    independent and the retriever is deterministic, so the result is identical to
    ``workers=1``; the distance and retriever must be picklable.
    """

    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    ranked: dict[int, Ranking] = {}
    if workers == 1:
        for i, query in enumerate(situations):
            ranked[i] = _rank_one(query, situations, distance, retriever, max_neighbours)
            if progress is not None:
                progress(len(ranked), len(situations))
    else:
        chunk = max(1, len(situations) // (workers * BATCHES_PER_WORKER))
        batches = [
            range(begin, min(begin + chunk, len(situations)))
            for begin in range(0, len(situations), chunk)
        ]
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(tuple(situations), distance, retriever, max_neighbours),
        ) as pool:
            for done in as_completed(
                [pool.submit(_rank_indices, list(batch)) for batch in batches]
            ):
                ranked.update(done.result())
                if progress is not None:
                    progress(len(ranked), len(situations))
    return {situation_key(situations[i]): ranked[i] for i in range(len(situations))}


Fit = Callable[[Sequence[Situation]], DistanceFunction]


def _rank_fold(
    held_out: str,
    situations: Sequence[Situation],
    fit: Fit,
    retriever: Retriever,
    max_neighbours: int,
) -> Rankings:
    """The held-out match's rankings, under the distance fitted on the other matches."""

    training = [situation for situation in situations if situation.match_id != held_out]
    distance = fit(training)
    return {
        situation_key(query): _nearest_keys(query, training, distance, retriever, max_neighbours)
        for query in situations
        if query.match_id == held_out
    }


_FoldState = tuple[Sequence[Situation], Fit, Retriever, int]
_fold_worker: dict[str, _FoldState] = {}


def _init_fold_worker(
    situations: Sequence[Situation], fit: Fit, retriever: Retriever, max_neighbours: int
) -> None:
    _fold_worker["state"] = (situations, fit, retriever, max_neighbours)


def _rank_fold_in_worker(held_out: str) -> Rankings:
    if "state" not in _fold_worker:
        raise RuntimeError("worker was not initialised")
    return _rank_fold(held_out, *_fold_worker["state"])


def per_fold_rankings(
    situations: Sequence[Situation],
    fit: Fit,
    retriever: Retriever,
    max_neighbours: int,
    progress: Callable[[int, int], None] | None = None,
    workers: int = 1,
) -> Rankings:
    """Like ``cross_match_rankings``, for a distance that is learned from data.

    For each match in turn, ``fit`` is called on the situations of every *other* match,
    and the resulting distance ranks that match's situations against those same other
    matches. So the held-out match never informs the distance used for its queries.

    ``workers > 1`` runs folds in that many processes, with identical results as long
    as ``fit`` is deterministic; ``fit`` and the retriever must then be picklable.
    """

    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    matches = sorted({situation.match_id for situation in situations})
    if len(matches) < 2:
        raise ValueError("per-fold rankings need >= 2 matches")
    rankings: Rankings = {}

    def record(fold: Rankings) -> None:
        rankings.update(fold)
        if progress is not None:
            progress(len(rankings), len(situations))

    if workers == 1:
        for held_out in matches:
            record(_rank_fold(held_out, situations, fit, retriever, max_neighbours))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_fold_worker,
            initargs=(tuple(situations), fit, retriever, max_neighbours),
        ) as pool:
            for done in as_completed(
                [pool.submit(_rank_fold_in_worker, match) for match in matches]
            ):
                record(done.result())
    return {  # in input order
        situation_key(situation): rankings[situation_key(situation)] for situation in situations
    }


def held_out_base_rate(target: Target, held_out_match: str | None) -> NDArray[np.float64]:
    """The target's base rate over every match but ``held_out_match`` (None: every match)."""

    training_labels = np.array(
        [
            label
            for (match, _), label in target.labels.items()
            if match != held_out_match and label is not None
        ],
        dtype=np.int64,
    )
    return base_rate(training_labels, len(target.classes))


def _held_out_base_rates(
    target: Target, queries: Sequence[SituationKey]
) -> dict[str, NDArray[np.float64]]:
    """For each of the queries' matches, the target's base rate over the other matches."""

    matches = dict.fromkeys(match for match, _ in queries)
    return {match: held_out_base_rate(target, match) for match in matches}


def labelled_queries(target: Target, keys: Sequence[SituationKey]) -> list[SituationKey]:
    """The ``keys`` whose label for the target is defined, in order."""

    return [key for key in keys if target.labels.get(key) is not None]


def base_rate_forecasts(target: Target, keys: Sequence[SituationKey]) -> Forecasts:
    """Forecast every labelled query with the class frequencies of the other matches."""

    queries = labelled_queries(target, keys)
    base_rates = _held_out_base_rates(target, queries)
    return observed_forecasts(target, queries, [base_rates[match] for match, _ in queries])


def precedent_forecasts(
    target: Target,
    rankings: Rankings,
    k: int,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
) -> Forecasts:
    """Forecast every labelled query from the outcomes of its k nearest labelled precedents."""

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    queries = labelled_queries(target, list(rankings))
    base_rates = _held_out_base_rates(target, queries)
    rows = []
    for query in queries:
        match, _ = query
        labelled = [target.labels.get(neighbour) for neighbour in rankings[query]]
        neighbours = [label for label in labelled if label is not None][:k]
        if len(neighbours) < k:
            raise ValueError(
                f"{target.name}: only {len(neighbours)} labelled precedents for {query}, need {k}; "
                "rank more neighbours"
            )
        rows.append(
            precedent_distribution(
                np.array(neighbours, dtype=np.int64), base_rates[match], prior_strength
            )
        )
    return observed_forecasts(target, queries, rows)


def observed_forecasts(
    target: Target, queries: list[SituationKey], rows: list[NDArray[np.float64]]
) -> Forecasts:
    """Each query's forecast (its row of probabilities) beside the outcome it had."""

    probs = np.array(rows, dtype=np.float64).reshape(len(queries), len(target.classes))
    y = np.array([target.labels[query] for query in queries], dtype=np.int64)
    return Forecasts(keys=tuple(queries), probs=probs, y=y)
