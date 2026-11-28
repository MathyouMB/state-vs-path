"""Precedent search for one moment of a match: the interface ``stratalign search`` and the
live browser share (P4-c, D19).

``LiveMatch.query_at(period, row)`` is the possession in progress, from its first frame to
``row`` (at most 5 s). ``PrecedentSearch.search(query)`` returns, under each distance, the
nearest situations from other matches by their first as many frames, and the forecasts
their outcomes give. ``query_dict``, ``result_dict`` and ``outcome_dict`` turn them into
plain data for JSON (the live browser's API and ``stratalign search --json``). Why it works
this way: ``docs/methods/precedent_search.md``.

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
from typing import Any

import numpy as np

from dataset_loaders.prepared import list_prepared
from dataset_loaders.sources.registry import DATASETS
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import GroupedCostDistance
from distance_similarity_functions.dtw.threads import max_threads
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from nearest_neighbor_retrieval_algorithms.feature_index import FeatureIndex
from pitch_orientation.attacking_direction import (
    infer_attacking_directions,
    normalize_window,
    orient_tracking,
)
from segmentation.possessions import (
    PREFIX_SECONDS,
    PossessionSegment,
    SituationWindow,
    ball_rejection,
    segment_possessions,
    situation_id,
    slice_tracking,
)
from soccer_situation_domain.events import SituationOutcome
from soccer_situation_domain.match import Match
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import FRAME_SECONDS

from .corpus import EvaluationCorpus, load_corpus
from .forecasting.prediction import DEFAULT_PRIOR_STRENGTH, precedent_distribution
from .protocol import Key, Target, held_out_base_rate, key_of
from .targets import targets

PREFIX_FRAMES = round(PREFIX_SECONDS / FRAME_SECONDS)  # 125: a corpus situation's length
MIN_PREFIX_FRAMES = round(1.0 / FRAME_SECONDS)  # search once 1 s of a possession is seen
DEFAULT_K = 20  # the evaluation's k (D6)

# The distances that can be searched live, with the evaluation's settings (``methods``),
# but without feature caching: live queries are new situations every time.
SEARCH_METHODS: dict[str, Callable[[Mapping[Key, str]], GroupedCostDistance]] = {
    "ball": lambda _: BallDTWDistance(),
    "multi_agent": MultiAgentDistance,
    "interaction": InteractionAwareDistance,
}

Progress = Callable[[str], None]


@dataclass(frozen=True)
class LiveQuery:
    """The current possession's first ``frames`` frames, ready to search with."""

    situation: Situation  # oriented: the possessing team attacks +x
    team: str  # "Home" | "Away", in possession
    possession_id: str
    period: int
    start_row: int  # the possession's first and last rows in the period
    end_row: int
    frames: int  # how much of it is in the query (up to PREFIX_FRAMES)
    corpus_key: Key  # the key this possession's 5 s situation has in a corpus

    @property
    def complete(self) -> bool:
        """True once the query is the whole 5 s situation, so the forecast is final."""

        return self.frames == PREFIX_FRAMES


@dataclass(frozen=True)
class NoQuery:
    """Why there is nothing to search with at this moment."""

    reason: str
    possession_id: str | None = None
    start_row: int | None = None
    frames: int = 0


class LiveMatch:
    """A match being watched: its possessions and attacking directions, worked out once."""

    def __init__(self, match: Match) -> None:
        self.match = match
        self.directions = infer_attacking_directions(match.tracking)
        self.segments = segment_possessions(match)
        self._by_period: dict[int, list[tuple[int, int, PossessionSegment]]] = {}
        for segment in self.segments:
            period = segment.possession.period
            first = int(match.frames[period][0])
            start, end = segment.start_frame - first, segment.end_frame - first
            self._by_period.setdefault(period, []).append((start, end, segment))

    def possessions(self, period: int | None = None) -> list[tuple[int, int, PossessionSegment]]:
        """``(start_row, end_row, segment)`` for each possession (of ``period``), in order."""

        if period is not None:
            return list(self._by_period.get(period, []))
        return [p for rows in self._by_period.values() for p in rows]

    def query_at(
        self, period: int, row: int, min_frames: int = MIN_PREFIX_FRAMES
    ) -> LiveQuery | NoQuery:
        """The query when the playhead is at ``row`` of ``period``: the possession in
        progress, from its first frame up to and including ``row`` (at most 5 s)."""

        if period not in self.match.tracking:
            raise KeyError(f"{self.match.match_id} has no period {period}")
        current = None
        for start, end, segment in self._by_period.get(period, []):
            if start <= row <= end:
                current = (start, end, segment)
            elif start > row:
                break
        if current is None:
            return NoQuery("no possession: the ball is dead or between teams")
        start, end, segment = current
        possession = segment.possession
        frames = min(row - start + 1, PREFIX_FRAMES)
        if frames < min_frames:
            seen, wanted = frames * FRAME_SECONDS, min_frames * FRAME_SECONDS
            return NoQuery(
                f"waiting for {wanted:g} s of the possession ({seen:.1f} s so far)",
                possession.id,
                start,
                frames,
            )
        prefix = slice_tracking(possession.tracking, 0, frames)
        rejected = ball_rejection(prefix.ball)
        if rejected:
            return NoQuery(
                f"cannot search: {rejected.replace('_', ' ')}", possession.id, start, frames
            )
        direction = self.directions.get((period, possession.team_id))
        if direction is None:
            return NoQuery("cannot search: no attacking direction for this team", possession.id)
        situation = Situation(
            id=f"{possession.id}-live{frames}",
            match_id=possession.match_id,
            period=period,
            tracking=orient_tracking(prefix, direction),
        )
        return LiveQuery(
            situation=situation,
            team=possession.team_id,
            possession_id=possession.id,
            period=period,
            start_row=start,
            end_row=end,
            frames=frames,
            corpus_key=(possession.match_id, situation_id(possession.id)),
        )

    def window(self, period: int, start_row: int, frames: int) -> SituationWindow:
        """The possession that starts at ``start_row`` of ``period``, oriented so its team
        attacks +x: its first ``frames`` frames, then the rest of it as the continuation."""

        segment = next(
            (
                segment
                for start, _, segment in self._by_period.get(period, [])
                if start == start_row
            ),
            None,
        )
        if segment is None:
            raise KeyError(f"no possession starts at row {start_row} of period {period}")
        possession = segment.possession
        length = len(possession.tracking.timestamps)
        observed = min(frames, length)
        cut = SituationWindow(
            situation=Situation(
                id=situation_id(possession.id),
                match_id=possession.match_id,
                period=period,
                tracking=slice_tracking(possession.tracking, 0, observed),
            ),
            continuation=slice_tracking(possession.tracking, observed, length),
            segment=segment,
            prefix_start_frame=segment.start_frame,
            prefix_end_frame=segment.start_frame + observed - 1,
        )
        return normalize_window(cut, self.directions)


@dataclass(frozen=True)
class Precedent:
    """A retrieved situation: where it is and what happened after it."""

    key: Key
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
        unknown = [m for m in methods if m not in SEARCH_METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; choose from {list(SEARCH_METHODS)}")
        if not methods:
            raise ValueError("need at least one method")
        if not corpus.situations:
            raise ValueError("the corpus has no situations")
        self.corpus = corpus
        self.methods = tuple(methods)
        self.threads = threads
        self._situations = {key_of(s): s for s in corpus.situations}
        self._targets: list[Target] = targets(corpus.outcomes)
        # The distances read the possessing team of every situation they see, queries
        # included: a query's team is added here for the length of its search.
        self._teams: dict[Key, str] = dict(corpus.teams)
        self._lock = threading.Lock()
        self._base_rates: dict[str | None, list[tuple[float, ...]]] = {}
        self.indexes: dict[str, FeatureIndex] = {}
        for name in self.methods:
            started = time.perf_counter()
            distance = SEARCH_METHODS[name](self._teams)
            self.indexes[name] = FeatureIndex.build(distance, corpus.situations, threads=threads)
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
            present = {m.dataset for m in list_prepared(corpus_dir)}
            datasets = [d for d in DATASETS if d in present]

        def loaded(dataset: str, match_id: str) -> None:
            if on_progress is not None:
                on_progress(f"loading {dataset}/{match_id}")

        corpus = load_corpus(corpus_dir, datasets, on_match=loaded)
        if on_progress is not None:
            on_progress(f"{len(corpus.situations)} situations from {len(corpus.matches)} matches")
        return cls(corpus, methods, max_threads() if threads is None else threads, on_progress)

    def __len__(self) -> int:
        return len(self.corpus.situations)

    def situation(self, key: Key) -> Situation:
        """A corpus situation (oriented, 5 s), by key."""

        return self._situations[key]

    def outcome(self, key: Key) -> SituationOutcome | None:
        """What happened after a corpus situation, or None if it is not in the corpus."""

        return self.corpus.outcomes.get(key)

    def precedent(self, key: Key, distance: float = 0.0) -> Precedent:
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
        unknown = [m for m in chosen if m not in self.indexes]
        if unknown:
            raise ValueError(f"not indexed: {unknown}; this search has {list(self.methods)}")
        match_id = query.situation.match_id
        exclude = match_id if exclude_own_match else None
        key = key_of(query.situation)
        with self._lock:
            rates = self._rates(exclude)
            self._teams[key] = query.team
            try:
                return [
                    self._search_one(name, query, k, exclude, rates, prior_strength)
                    for name in chosen
                ]
            finally:
                del self._teams[key]

    def _search_one(
        self,
        name: str,
        query: LiveQuery,
        k: int,
        exclude: str | None,
        rates: list[tuple[float, ...]],
        prior_strength: float,
    ) -> MethodSearch:
        index = self.indexes[name].prefix(query.frames)
        try:
            hits, stats = index.search_with_stats(query.situation, k, exclude)
        except ValueError as error:  # e.g. too few players tracked for the team shape
            return MethodSearch(name, query.frames, error=str(error))
        precedents = tuple(self.precedent(h.key, h.distance) for h in hits)
        forecasts = []
        for target, rate in zip(self._targets, rates, strict=True):
            labels = [target.labels[h.key] for h in hits]
            known = np.array([v for v in labels if v is not None], dtype=np.int64)
            prior = np.array(rate)
            forecast = precedent_distribution(known, prior, prior_strength)
            forecasts.append(
                Forecast(
                    target=target.name,
                    classes=target.classes,
                    probabilities=tuple(float(p) for p in forecast),
                    base_rate=rate,
                    labelled=len(known),
                )
            )
        return MethodSearch(
            method=name,
            frames=query.frames,
            precedents=precedents,
            forecasts=tuple(forecasts),
            candidates=stats.candidates,
            scored=stats.scored,
            seconds=stats.bound_seconds + stats.refine_seconds,
        )

    def _rates(self, exclude: str | None) -> list[tuple[float, ...]]:
        """Each target's base rate over the corpus without ``exclude``'s situations."""

        if exclude not in self._base_rates:
            self._base_rates[exclude] = [
                tuple(float(p) for p in held_out_base_rate(target, exclude))
                for target in self._targets
            ]
        return self._base_rates[exclude]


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
