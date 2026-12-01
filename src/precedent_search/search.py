"""Precedent search for one moment of a match: the interface ``stratalign search`` and the
live browser share (P4-c, D19).

``PrecedentSearch.search(query)`` returns, under each distance, the nearest situations
from other matches by the first as many frames as the query has (``live_match``), and the
forecasts their outcomes give. Why it works this way: ``docs/methods/precedent_search.md``.

    search = PrecedentSearch.load(Path("outputs/corpus"))
    query = LiveMatch(match).query_at(period=1, row=12_345)
    if isinstance(query, LiveQuery):
        for result in search.search(query):
            print(result.method, result.precedents[0].distance)
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dataset_loaders.prepared import list_prepared
from dataset_loaders.sources.registry import DATASETS
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import GroupedCostDistance
from distance_similarity_functions.dtw.threads import max_threads
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.corpus import EvaluationCorpus, load_corpus
from evaluation.forecasting.prediction import (
    DEFAULT_PRIOR_STRENGTH,
    PRIMARY_K,
    precedent_distribution,
)
from evaluation.protocol import Target, held_out_base_rate
from evaluation.targets import targets
from nearest_neighbor_retrieval_algorithms.feature_index import FeatureIndex, IndexHit
from nearest_neighbor_retrieval_algorithms.state_index import StateIndex
from soccer_situation_domain.events import SituationOutcome
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

from .live_match import LiveQuery

DEFAULT_K = PRIMARY_K

# The distances that can be searched live, with the evaluation's settings (``methods``),
# but without feature caching: live queries are new situations every time.
SEARCH_METHODS: dict[str, Callable[[Mapping[SituationKey, str]], GroupedCostDistance]] = {
    "ball": lambda _: BallDTWDistance(),
    "multi_agent": MultiAgentDistance,
    "interaction": InteractionAwareDistance,
    "end_state": EndStateDistance,
}

Progress = Callable[[str], None]


@dataclass(frozen=True)
class Precedent:
    """A retrieved situation: where it is and what happened after it."""

    key: SituationKey
    dataset: str
    period: int
    start_row: int
    distance: float
    outcome: SituationOutcome


@dataclass(frozen=True)
class Forecast:
    """One target's forecast from the precedents, beside the base rate it shrinks toward."""

    target: str
    classes: tuple[str, ...]
    probabilities: tuple[float, ...]
    base_rate: tuple[float, ...]
    labelled: int  # precedents with a label for this target


@dataclass(frozen=True)
class MethodSearch:
    """One distance's answer for a query (or why it could not give one)."""

    method: str
    frames: int
    precedents: tuple[Precedent, ...] = ()
    forecasts: tuple[Forecast, ...] = ()
    candidates: int = 0
    scored: int = 0
    seconds: float = 0.0
    error: str | None = None


def prefix_index(
    distance: GroupedCostDistance, situations: Sequence[Situation], threads: int
) -> FeatureIndex | StateIndex:
    """An index whose ``prefix(frames)`` compares the situations cut to ``frames`` frames:
    the first ``frames`` frames of each, or, for the end state, its state after them."""

    if isinstance(distance, EndStateDistance):
        return StateIndex.build(distance, situations, threads)
    return FeatureIndex.build(distance, situations, threads=threads)


class PrecedentSearch:
    """The corpus, indexed under each distance, for exact prefix searches.

    Safe to share between threads: searches run one at a time (the compiled parallel
    kernels are not re-entrant).
    """

    def __init__(
        self,
        corpus: EvaluationCorpus,
        methods: Sequence[str] = tuple(SEARCH_METHODS),
        threads: int = 1,
        on_progress: Progress | None = None,
    ) -> None:
        unknown = [method for method in methods if method not in SEARCH_METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; choose from {list(SEARCH_METHODS)}")
        if not methods:
            raise ValueError("need at least one method")
        if not corpus.situations:
            raise ValueError("the corpus has no situations")
        self.corpus = corpus
        self.methods = tuple(methods)
        self.threads = threads
        self._situations = {situation_key(situation): situation for situation in corpus.situations}
        self._targets: list[Target] = targets(corpus.outcomes)
        # The distances read the possessing team of every situation they see, queries
        # included: a query's team is added here for the length of its search.
        self._teams: dict[SituationKey, str] = dict(corpus.teams)
        self._lock = threading.Lock()
        self._base_rates: dict[str | None, list[tuple[float, ...]]] = {}
        self.indexes: dict[str, FeatureIndex | StateIndex] = {}
        for name in self.methods:
            started = time.perf_counter()
            distance = SEARCH_METHODS[name](self._teams)
            self.indexes[name] = prefix_index(distance, corpus.situations, threads)
            if on_progress is not None:
                seconds = time.perf_counter() - started
                on_progress(
                    f"indexed {len(corpus.situations)} situations for {name} in {seconds:.1f} s"
                )

    @classmethod
    def load(
        cls,
        corpus_dir: Path,
        datasets: Sequence[str] | None = None,
        methods: Sequence[str] = tuple(SEARCH_METHODS),
        threads: int | None = None,
        on_progress: Progress | None = None,
    ) -> PrecedentSearch:
        """Build the evaluation corpus of ``datasets`` (``load_corpus``) and index it.
        ``datasets`` defaults to every dataset with prepared matches, ``threads`` to
        every core."""

        if datasets is None:
            present = {prepared.dataset for prepared in list_prepared(corpus_dir)}
            datasets = [dataset for dataset in DATASETS if dataset in present]

        def loaded(dataset: str, match_id: str) -> None:
            if on_progress is not None:
                on_progress(f"loading {dataset}/{match_id}")

        corpus = load_corpus(corpus_dir, datasets, on_match=loaded)
        if on_progress is not None:
            on_progress(f"{len(corpus.situations)} situations from {len(corpus.matches)} matches")
        return cls(corpus, methods, max_threads() if threads is None else threads, on_progress)

    def __len__(self) -> int:
        return len(self.corpus.situations)

    def situation(self, key: SituationKey) -> Situation:
        """A corpus situation (oriented, 5 s), by key."""

        return self._situations[key]

    def outcome(self, key: SituationKey) -> SituationOutcome | None:
        """What happened after a corpus situation, or None if it is not in the corpus."""

        return self.corpus.outcomes.get(key)

    def precedent(self, key: SituationKey, distance: float = 0.0) -> Precedent:
        situation = self._situations[key]
        return Precedent(
            key=key,
            dataset=self.corpus.datasets[situation.match_id],
            period=situation.period,
            start_row=self.corpus.start_rows.get(key, 0),
            distance=distance,
            outcome=self.corpus.outcomes[key],
        )

    def search(
        self,
        query: LiveQuery,
        k: int = DEFAULT_K,
        methods: Sequence[str] | None = None,
        exclude_own_match: bool = True,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    ) -> list[MethodSearch]:
        """Under each distance, the k nearest corpus situations to the query (by their
        first ``query.frames`` frames) and the forecasts their outcomes give.

        With ``exclude_own_match`` (the default, as in the evaluation) nothing from the
        query's own match is retrieved or counted in the base rate.
        """

        chosen = self.methods if methods is None else tuple(methods)
        unknown = [method for method in chosen if method not in self.indexes]
        if unknown:
            raise ValueError(f"not indexed: {unknown}; this search has {list(self.methods)}")
        exclude_match = query.situation.match_id if exclude_own_match else None
        key = situation_key(query.situation)
        with self._lock:
            base_rates = self._held_out_base_rates(exclude_match)
            self._teams[key] = query.team
            try:
                return [
                    self._search_one(name, query, k, exclude_match, base_rates, prior_strength)
                    for name in chosen
                ]
            finally:
                del self._teams[key]

    def _search_one(
        self,
        name: str,
        query: LiveQuery,
        k: int,
        exclude_match: str | None,
        base_rates: list[tuple[float, ...]],
        prior_strength: float,
    ) -> MethodSearch:
        index = self.indexes[name].prefix(query.frames)
        try:
            hits, stats = index.search_with_stats(query.situation, k, exclude_match)
        except ValueError as error:  # e.g. too few players tracked for the team shape
            return MethodSearch(name, query.frames, error=str(error))
        return MethodSearch(
            method=name,
            frames=query.frames,
            precedents=tuple(self.precedent(hit.key, hit.distance) for hit in hits),
            forecasts=self._forecasts(hits, base_rates, prior_strength),
            candidates=stats.candidates,
            scored=stats.scored,
            seconds=stats.bound_seconds + stats.refine_seconds,
        )

    def _forecasts(
        self,
        hits: Sequence[IndexHit],
        base_rates: list[tuple[float, ...]],
        prior_strength: float,
    ) -> tuple[Forecast, ...]:
        """Each target's forecast from the outcomes of the precedents found."""

        forecasts = []
        for target, base_rate in zip(self._targets, base_rates, strict=True):
            labels = [target.labels[hit.key] for hit in hits]
            known = np.array([label for label in labels if label is not None], dtype=np.int64)
            prior = np.array(base_rate)
            forecast = precedent_distribution(known, prior, prior_strength)
            forecasts.append(
                Forecast(
                    target=target.name,
                    classes=target.classes,
                    probabilities=tuple(float(probability) for probability in forecast),
                    base_rate=base_rate,
                    labelled=len(known),
                )
            )
        return tuple(forecasts)

    def _held_out_base_rates(self, held_out_match: str | None) -> list[tuple[float, ...]]:
        """Each target's base rate over the corpus without ``held_out_match``'s situations."""

        if held_out_match not in self._base_rates:
            self._base_rates[held_out_match] = [
                tuple(float(rate) for rate in held_out_base_rate(target, held_out_match))
                for target in self._targets
            ]
        return self._base_rates[held_out_match]
