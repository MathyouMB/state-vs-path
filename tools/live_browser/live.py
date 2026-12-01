"""What the live browser serves: playback and live precedent search.

Playback is ``playback.Corpus``: the match list, a match's overview and its tracking in
float32 chunks, with frames addressed by row index within a period.

Search goes through ``precedent_search``, the same interface as
``stratalign search``. Synthetic play (Google Research Football, prepared apart from the
corpus) can be watched and searched from, but is never searched as precedents (D15, D34);
its possessions are labelled as the corpus would label them, so the outcome can be shown. Indexing the corpus takes a few seconds (about 12 s for all four
datasets), so it runs in a background thread when the server starts; until it is done,
``live`` raises ``NotReadyError`` and the page plays matches without predictions.

Everything here is plain data (dicts, lists, bytes), so ``server.py`` only routes and
encodes.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evaluation.corpus import EvaluationCorpus, build_corpus
from precedent_search.live_match import PREFIX_FRAMES, LiveMatch, LiveQuery
from precedent_search.search import DEFAULT_K, SEARCH_METHODS, PrecedentSearch
from precedent_search.serialise import outcome_dict, query_dict, result_dict
from segmentation.situations import situation_id
from soccer_situation_domain.events import SituationOutcome
from soccer_situation_domain.situation import SituationKey

from .playback import Corpus

MAX_K = 100


class NotReadyError(RuntimeError):
    """The corpus is still being indexed (or indexing failed)."""


class UnknownSituationError(KeyError):
    """No corpus situation with that key."""


def _xy(value: float) -> float | None:
    return round(value, 2) if math.isfinite(value) else None  # JSON has no NaN


class LiveBrowser:
    """Playback of the prepared corpus (and of synthetic play in ``synthetic_dir``) plus a
    ``PrecedentSearch`` over the corpus.

    Safe to share between the server's request threads.
    """

    def __init__(
        self,
        corpus_dir: Path,
        datasets: Sequence[str] | None = None,
        methods: Sequence[str] = tuple(SEARCH_METHODS),
        threads: int | None = None,
        cache_size: int = 2,
        synthetic_dir: Path | None = None,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.corpus = Corpus(self.corpus_dir, cache_size, synthetic_dir)
        self.synthetic_datasets = self.corpus.synthetic_datasets()
        self.datasets = None if datasets is None else list(datasets)
        self.methods = list(methods)
        self.threads = threads
        self._search: PrecedentSearch | None = None
        self._message = "not started"
        self._error: str | None = None
        self._seconds: float | None = None
        self._lock = threading.Lock()
        self._live: OrderedDict[tuple[str, str], LiveMatch] = OrderedDict()
        self._synthetic_labels: OrderedDict[tuple[str, str], EvaluationCorpus] = OrderedDict()
        self._cache_size = cache_size

    # --- indexing ---------------------------------------------------------------------

    def index(self) -> None:
        """Build the search (blocking). ``start_indexing`` runs this in a thread."""

        started = time.perf_counter()

        def progress(message: str) -> None:
            self._message = message

        try:
            search = PrecedentSearch.load(
                self.corpus_dir, self.datasets, self.methods, self.threads, progress
            )
        except (OSError, ValueError, KeyError, RuntimeError) as error:  # shown on the page
            self._error = f"{type(error).__name__}: {error}"
            self._message = "indexing failed"
            return
        self._seconds = time.perf_counter() - started
        self.datasets = list(dict.fromkeys(search.corpus.datasets.values()))
        self._search = search
        self._message = f"{len(search)} situations from {len(search.corpus.matches)} matches"

    def start_indexing(self) -> threading.Thread:
        thread = threading.Thread(target=self.index, name="live-browser-index", daemon=True)
        thread.start()
        return thread

    def status(self) -> dict[str, Any]:
        search = self._search
        return {
            "ready": search is not None,
            "message": self._message,
            "error": self._error,
            "seconds": None if self._seconds is None else round(self._seconds, 1),
            "datasets": self.datasets,
            "synthetic_datasets": self.synthetic_datasets,
            "methods": self.methods,
            "situations": None if search is None else len(search),
            "matches": None if search is None else len(search.corpus.matches),
            "prefix_frames": PREFIX_FRAMES,
            "default_k": DEFAULT_K,
        }

    @property
    def search(self) -> PrecedentSearch | None:
        """The search, once the corpus is indexed."""

        return self._search

    def _ready(self) -> PrecedentSearch:
        if self._search is None:
            raise NotReadyError(self._error or f"still indexing the corpus ({self._message})")
        return self._search

    # --- matches ------------------------------------------------------------------------

    def live_match(self, dataset: str, match_id: str) -> LiveMatch:
        key = (dataset, match_id)
        with self._lock:
            if key in self._live:
                self._live.move_to_end(key)
                return self._live[key]
        live = LiveMatch(self.corpus.load(dataset, match_id))
        with self._lock:
            self._live[key] = live
            while len(self._live) > self._cache_size:
                self._live.popitem(last=False)
        return live

    def _labels(self, dataset: str, match_id: str) -> EvaluationCorpus:
        """A synthetic match's situations, kept and labelled exactly as the corpus would."""

        key = (dataset, match_id)
        with self._lock:
            if key in self._synthetic_labels:
                self._synthetic_labels.move_to_end(key)
                return self._synthetic_labels[key]
        labels = build_corpus([(dataset, self.live_match(dataset, match_id).match)])
        with self._lock:
            self._synthetic_labels[key] = labels
            while len(self._synthetic_labels) > self._cache_size:
                self._synthetic_labels.popitem(last=False)
        return labels

    def _outcome(self, dataset: str, key: SituationKey) -> SituationOutcome | None:
        """What happened after a situation: from the corpus, or for synthetic play from
        its own labels. ``None`` if it has no situation there (or the corpus is indexing)."""

        match_id, _ = key
        if dataset in self.synthetic_datasets:
            return self._labels(dataset, match_id).outcomes.get(key)
        search = self._search
        return None if search is None else search.outcome(key)

    def situations(self, dataset: str, match_id: str) -> list[dict[str, Any]]:
        """Each possession of the match, in order, and whether its 5 s situation is in the
        corpus (``None`` for all while indexing), with what happened after it. A synthetic
        match's possessions count as in the corpus when the corpus would have kept them."""

        live = self.live_match(dataset, match_id)
        known = self._search is not None or dataset in self.synthetic_datasets
        out = []
        for start, end, segment in live.possessions():
            outcome = self._outcome(dataset, (match_id, situation_id(segment.possession.id)))
            out.append(
                {
                    "possession_id": segment.possession.id,
                    "period": segment.possession.period,
                    "team": segment.possession.team_id,
                    "start": start,
                    "end": end,
                    "in_corpus": outcome is not None if known else None,
                    "outcome": outcome_dict(outcome),
                }
            )
        return out

    # --- search ------------------------------------------------------------------------

    def live(
        self,
        dataset: str,
        match_id: str,
        period: int,
        row: int,
        k: int = DEFAULT_K,
        include_own_match: bool = False,
    ) -> dict[str, Any]:
        """The query at ``row`` of ``period`` and, if there is one, every distance's
        precedents and forecasts."""

        if not 1 <= k <= MAX_K:
            raise ValueError(f"k must be in 1..{MAX_K}, got {k}")
        search = self._ready()
        live = self.live_match(dataset, match_id)
        query = live.query_at(period, row)
        answer: dict[str, Any] = {"row": row, "period": period, "query": query_dict(query)}
        if not isinstance(query, LiveQuery):
            answer.update(results=[], actual=None, query_ball=[])
            return answer
        started = time.perf_counter()
        results = search.search(query, k=k, exclude_own_match=not include_own_match)
        answer["ms"] = round(1000 * (time.perf_counter() - started), 2)
        answer["results"] = [result_dict(r) for r in results]
        answer["actual"] = outcome_dict(self._outcome(dataset, query.corpus_key))
        ball = query.situation.tracking.ball
        answer["query_ball"] = [[_xy(float(x)), _xy(float(y))] for x, y in ball[:, :2]]
        return answer

    def situation(self, match_id: str, situation_id: str) -> dict[str, Any]:
        """A corpus situation's 5 s, oriented (the possessing team attacks +x), for the
        precedent preview: per frame the ball, then the home slots, then the away slots."""

        search = self._ready()
        key = (match_id, situation_id)
        try:
            situation = search.situation(key)
        except KeyError:
            raise UnknownSituationError(f"{match_id}/{situation_id}") from None
        precedent = search.precedent(key)
        t = situation.tracking
        frames = [
            [[_xy(float(t.ball[i, 0])), _xy(float(t.ball[i, 1]))]]
            + [[_xy(float(x)), _xy(float(y))] for x, y in t.home_players[i]]
            + [[_xy(float(x)), _xy(float(y))] for x, y in t.away_players[i]]
            for i in range(len(t.timestamps))
        ]
        return {
            "match_id": match_id,
            "id": situation_id,
            "dataset": precedent.dataset,
            "period": precedent.period,
            "start_row": precedent.start_row,
            "team": search.corpus.teams[key],
            "n_home": int(t.home_players.shape[1]),
            "n_away": int(t.away_players.shape[1]),
            "outcome": outcome_dict(precedent.outcome),
            "frames": frames,
        }
