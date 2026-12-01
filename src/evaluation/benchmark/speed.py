"""Speed and pruning of exact k-NN search as the corpus grows (P4-b exit criterion).

``run_benchmark(situations, teams, config)`` builds a ``FeatureIndex`` (or, with
``config.index == "clustered"``, a ``ClusteredFeatureIndex``, and with ``"signatures"`` one
ordered by prefix signatures, ``PrefixSignatureIndex``, D38) over corpora of
increasing size: the real situations, then augmented variants of them
(``augmentation.augmented_corpus``; speed only, never quality, D15). Each corpus
is searched with the same queries, each query excluding its own match (as
the evaluation does), and the following are recorded:

- build time and index memory;
- per-query latency (median, 95th percentile, max), split into bounding and refining;
- how many candidates were scored exactly (pruning);
- for the first ``verify`` queries, whether the result equals an exhaustive search
  (every candidate scored), which is the "no false dismissals" check at scale.

The queries are real situations, or with ``query_pool`` the situations of other matches,
such as Google Research Football games, which are never indexed (D35). With
``config.prefix_frames`` the queries are searched at each of those lengths instead: cut
to their first frames and searched in the index's ``prefix``, as the live search searches
a possession in progress (D19); for ``end_state`` the index is then a ``StateIndex``
(D32). There is one row of results per corpus size and query length. With
``config.growing`` each query is instead followed a frame at a time, from the first of
those lengths to the last, by a ``GrowingSearch`` that updates its answer (D37): a row
times the updates that reach its length, and every update is kept (``updates.csv``).

Latency is one query at a time. Bounding every candidate (most of a query's time on a
large index) runs on ``config.threads`` threads; the rest of a query is single-threaded.
``hardware_info`` records the machine and the thread count, as the program's
latency-honesty rule asks (Section 9).
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numba
import numpy as np

from dataset_loaders.prepared import list_prepared
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import GroupedCostDistance
from distance_similarity_functions.dtw.threads import check_threads
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.corpus import EvaluationCorpus, build_corpus
from evaluation.forecasting.prediction import PRIMARY_K
from nearest_neighbor_retrieval_algorithms.clustered_index import ClusteredFeatureIndex
from nearest_neighbor_retrieval_algorithms.feature_index import (
    FeatureIndex,
    IndexHit,
    IndexSearchStats,
)
from nearest_neighbor_retrieval_algorithms.growing_search import GrowingSearch, GrowingSearchStats
from nearest_neighbor_retrieval_algorithms.prefix_signature_index import PrefixSignatureIndex
from nearest_neighbor_retrieval_algorithms.state_index import StateIndex
from segmentation.possessions import slice_tracking
from soccer_situation_domain.situation import Situation, SituationKey, situation_key
from soccer_situation_domain.tracking import FRAME_SECONDS

from .augmentation import augmented_corpus

BenchmarkMethod = Literal["ball", "multi_agent", "interaction", "end_state"]
METHOD_NAMES: tuple[BenchmarkMethod, ...] = ("ball", "multi_agent", "interaction", "end_state")
DEFAULT_SIZES = (10_000, 100_000, 1_000_000)
IndexKind = Literal["flat", "clustered", "signatures"]
INDEX_KINDS: tuple[IndexKind, ...] = ("flat", "clustered", "signatures")
INDEX_CLASSES: dict[IndexKind, type[FeatureIndex]] = {
    "flat": FeatureIndex,
    "clustered": ClusteredFeatureIndex,
    "signatures": PrefixSignatureIndex,
}


def benchmark_distance(
    method: BenchmarkMethod, teams: Mapping[SituationKey, str]
) -> GroupedCostDistance:
    """The evaluation's distance by name (default window and weights), without caching."""

    if method == "ball":
        return BallDTWDistance()
    if method == "multi_agent":
        return MultiAgentDistance(teams)
    if method == "interaction":
        return InteractionAwareDistance(teams)
    if method == "end_state":
        return EndStateDistance(teams)
    raise ValueError(f"unknown method {method!r}; choose from {list(METHOD_NAMES)}")


@dataclass(frozen=True)
class BenchmarkConfig:
    method: BenchmarkMethod = "multi_agent"
    sizes: tuple[int, ...] = DEFAULT_SIZES
    queries: int = 50
    k: int = PRIMARY_K
    verify: int = 3  # queries also checked against an exhaustive search, per size
    seed: int = 0
    threads: int = 1  # threads for bounding each query (results are the same for any)
    index: IndexKind = "flat"  # FeatureIndex, or a tree of boxes (identical results)
    prefix_frames: tuple[int, ...] = ()  # query lengths searched as live (D35); () is whole
    growing: bool = False  # follow each query a frame at a time over prefix_frames (D37)

    def __post_init__(self) -> None:
        if self.index not in INDEX_KINDS:
            raise ValueError(f"unknown index {self.index!r}; choose from {list(INDEX_KINDS)}")
        if self.method not in METHOD_NAMES:
            raise ValueError(f"unknown method {self.method!r}; choose from {list(METHOD_NAMES)}")
        if not self.sizes or min(self.sizes) < 1:
            raise ValueError("sizes must be positive")
        if self.queries < 1 or self.k < 1:
            raise ValueError("queries and k must be >= 1")
        if not 0 <= self.verify <= self.queries:
            raise ValueError("verify must be between 0 and queries")
        if any(frames < 1 for frames in self.prefix_frames):
            raise ValueError("prefix lengths must be at least one frame")
        if list(self.prefix_frames) != sorted(set(self.prefix_frames)):
            raise ValueError("prefix lengths must be distinct and increasing")
        if self.prefix_frames and self.method == "end_state" and self.index != "flat":
            raise ValueError("end_state's prefixes are searched in a StateIndex, never clustered")
        if self.growing:
            self._check_growing()
        check_threads(self.threads)

    def _check_growing(self) -> None:
        if not self.prefix_frames:
            raise ValueError("a growing search needs the prefix lengths to report")
        if self.method == "end_state":
            raise ValueError("end_state compares one state, not a sequence: nothing to grow")
        if self.index != "flat":
            raise ValueError("a growing search runs over the flat index")


@dataclass(frozen=True)
class SizeResult:
    """The results at one corpus size for queries of one length."""

    size: int
    frames: int  # the queries' length: the whole situation, or a prefix of it (D35)
    real: int  # real situations in the corpus
    augmented: int
    build_seconds: float
    index_bytes: int
    latency_ms_median: float
    latency_ms_p95: float
    latency_ms_max: float
    bound_ms_median: float
    refine_ms_median: float
    scored_median: float  # candidates scored exactly per query
    pruned_fraction_median: float
    pruned_fraction_min: float
    verified: int
    verified_identical: bool
    bounded_median: float  # candidates given their own lower bound per query


@dataclass(frozen=True)
class GrowingUpdate:
    """One update of a growing search (``BenchmarkConfig.growing``): a query one frame
    longer than the last, or, at the first length, the search's start."""

    size: int
    query: int  # the query's position among the queries
    frames: int
    latency_ms: float
    bound_ms: float
    refine_ms: float
    scored: int  # exact distances computed: tables grown and started
    started: int  # tables started from the first frame
    tables: int  # tables kept after the update


@dataclass(frozen=True)
class BenchmarkResult:
    config: BenchmarkConfig
    hardware: dict[str, Any]
    sizes: list[SizeResult] = field(default_factory=list)
    updates: list[GrowingUpdate] = field(default_factory=list)  # every update, when growing


def hardware_info(threads: int = 1) -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        memory = None
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_bytes": memory,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "threads_per_query": threads,
    }


def load_query_pool(folder: Path, matches: int, seed: int) -> EvaluationCorpus:
    """The situations of ``matches`` prepared matches in ``folder``, drawn with ``seed``:
    a ``query_pool`` for ``run_benchmark``, such as Google Research Football games from
    ``outputs/synthetic`` (D35)."""

    prepared = list_prepared(folder)
    if not prepared:
        raise FileNotFoundError(f"no prepared matches in {folder}")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(prepared), size=min(matches, len(prepared)), replace=False)
    chosen = [prepared[int(i)] for i in sorted(picks)]
    return build_corpus((match.dataset, match.load()) for match in chosen)


def prefix_query(situation: Situation, frames: int) -> Situation:
    """The situation's first ``frames`` frames: a live query that far into its possession
    (D19). A situation of that length is returned as it is."""

    if frames == len(situation.tracking.timestamps):
        return situation
    return Situation(
        id=f"{situation.id}-first{frames}",
        match_id=situation.match_id,
        period=situation.period,
        tracking=slice_tracking(situation.tracking, 0, frames),
    )


def run_benchmark(
    situations: Sequence[Situation],
    teams: Mapping[SituationKey, str],
    config: BenchmarkConfig,
    on_progress: Callable[[str], None] | None = None,
    query_pool: EvaluationCorpus | None = None,
) -> BenchmarkResult:
    """Benchmark ``config.method`` at every size in ``config.sizes`` (see module docstring).

    ``situations`` are real, oriented situations and ``teams`` their possessing teams. The
    queries are drawn from ``query_pool``, which is never indexed, or without one from
    ``situations``.
    """

    def say(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    all_teams: dict[SituationKey, str] = dict(teams)  # grows with variants and cut queries
    if query_pool is not None:
        all_teams.update(query_pool.teams)
    picked = _pick_queries(situations if query_pool is None else query_pool.situations, config)
    lengths = _query_lengths(picked, config)
    queries = {} if config.growing else {f: _cut_queries(picked, f, all_teams) for f in lengths}
    distance = benchmark_distance(config.method, all_teams)
    result = BenchmarkResult(config, hardware_info(config.threads))

    for size in config.sizes:
        say(f"size {size:,}: building the index")
        index, build_seconds = _build_index(distance, situations, teams, all_teams, size, config)
        say(f"size {size:,}: built in {build_seconds:.1f}s")
        built = BuiltIndex(size, min(size, len(situations)), build_seconds, index.nbytes)
        if config.growing:
            assert isinstance(index, FeatureIndex)  # a StateIndex is never grown
            growing = GrowingQueries(index, picked, lengths, all_teams, config)
            result.sizes.extend(growing.rows(built, say, result.updates))
        for frames, length_queries in queries.items():
            searched = _searched_index(index, frames, config)
            say(f"size {size:,}: searching {len(length_queries)} queries of {_seconds(frames)} s")
            latencies, searches = _time_searches(searched, length_queries, config.k)
            identical = _verified(searched, length_queries[: config.verify], config.k, say)
            verified = min(config.verify, len(length_queries))
            result.sizes.append(
                _size_result(built, frames, latencies, searches, verified, identical)
            )
        del index
    return result


def _pick_queries(situations: Sequence[Situation], config: BenchmarkConfig) -> list[Situation]:
    """``config.queries`` of the situations (all of them if there are fewer), drawn
    without replacement with ``config.seed``."""

    rng = np.random.default_rng(config.seed)
    picks = rng.choice(len(situations), size=min(config.queries, len(situations)), replace=False)
    return [situations[int(i)] for i in picks]


def _query_lengths(queries: Sequence[Situation], config: BenchmarkConfig) -> tuple[int, ...]:
    """The lengths, in frames, the queries are searched at: ``config.prefix_frames``, or
    their whole length."""

    whole = len(queries[0].tracking.timestamps)
    if any(frames > whole for frames in config.prefix_frames):
        raise ValueError(f"prefix lengths must be at most the queries' {whole} frames")
    return config.prefix_frames or (whole,)


def _cut_queries(
    queries: Sequence[Situation], frames: int, all_teams: dict[SituationKey, str]
) -> list[Situation]:
    """Each query's first ``frames`` frames (``prefix_query``), its team added to
    ``all_teams``, which the distance reads."""

    cut = [prefix_query(query, frames) for query in queries]
    for query, part in zip(queries, cut, strict=True):
        all_teams[situation_key(part)] = all_teams[situation_key(query)]
    return cut


def _build_index(
    distance: GroupedCostDistance,
    situations: Sequence[Situation],
    teams: Mapping[SituationKey, str],
    all_teams: dict[SituationKey, str],
    size: int,
    config: BenchmarkConfig,
) -> tuple[FeatureIndex | StateIndex, float]:
    """An index of ``size`` situations (the real ones, then augmented variants), and the
    seconds it took to build. Each variant's team is added to ``all_teams``, which the
    distance reads. ``end_state``'s prefixes need its states after every frame, a
    ``StateIndex``."""

    def corpus() -> Iterator[Situation]:
        for situation, team in augmented_corpus(situations, teams, size, config.seed):
            all_teams[situation_key(situation)] = team
            yield situation

    start = time.perf_counter()
    index: FeatureIndex | StateIndex
    if config.prefix_frames and isinstance(distance, EndStateDistance):
        index = StateIndex.build(distance, corpus(), config.threads, size=size)
    else:
        kind = INDEX_CLASSES[config.index]
        index = kind.build(distance, corpus(), size=size, threads=config.threads)
    return index, time.perf_counter() - start


def _searched_index(
    index: FeatureIndex | StateIndex, frames: int, config: BenchmarkConfig
) -> FeatureIndex:
    """Where queries of ``frames`` frames are searched: with ``config.prefix_frames`` the
    index cut to that length, as the live search cuts it; otherwise the index itself."""

    if config.prefix_frames:
        return index.prefix(frames)
    assert isinstance(index, FeatureIndex)  # a StateIndex is only built for prefixes
    return index


def _time_searches(
    index: FeatureIndex, queries: Sequence[Situation], k: int
) -> tuple[list[float], list[IndexSearchStats]]:
    """Each query's latency in seconds and its search's stats, after one warm-up search."""

    index.search(queries[0], k, queries[0].match_id)  # compile and warm up
    latencies: list[float] = []
    searches: list[IndexSearchStats] = []
    for query in queries:
        query_start = time.perf_counter()
        _, stats = index.search_with_stats(query, k, exclude_match=query.match_id)
        latencies.append(time.perf_counter() - query_start)
        searches.append(stats)
    return latencies, searches


def _verified(
    index: FeatureIndex,
    queries: Sequence[Situation],
    k: int,
    say: Callable[[str], None],
) -> bool:
    """Whether every query finds exactly what an exhaustive search (every candidate
    scored) finds."""

    identical = True
    for query in queries:
        say(f"verifying {query.match_id}/{query.id} against every candidate")
        fast = index.search(query, k, exclude_match=query.match_id)
        identical &= fast == index.exhaustive_search(query, k, query.match_id)
    return identical


@dataclass(frozen=True)
class BuiltIndex:
    """What a row of results says about the index its queries were searched in."""

    size: int
    real: int  # real situations in it
    build_seconds: float
    index_bytes: int


class GrowingQueries:
    """The queries followed a frame at a time by a ``GrowingSearch`` (D37), from the first
    of ``lengths`` to the last: every update is recorded, and those reaching one of
    ``lengths`` are reported as its row, the first of them being the search's start."""

    def __init__(
        self,
        index: FeatureIndex,
        queries: Sequence[Situation],
        lengths: Sequence[int],
        all_teams: dict[SituationKey, str],
        config: BenchmarkConfig,
    ) -> None:
        self.index = index
        self.queries = queries
        self.lengths = lengths
        self.all_teams = all_teams  # gains the team of every cut query
        self.config = config

    def rows(
        self, built: BuiltIndex, say: Callable[[str], None], updates: list[GrowingUpdate]
    ) -> list[SizeResult]:
        """One row per length, after following every query; each update goes in ``updates``."""

        first, last = self.lengths[0], self.lengths[-1]
        say(
            f"size {built.size:,}: following {len(self.queries)} queries from {_seconds(first)} s "
            f"to {_seconds(last)} s, a frame at a time"
        )
        self._warm_up()
        latencies: dict[int, list[float]] = {frames: [] for frames in self.lengths}
        searches: dict[int, list[IndexSearchStats]] = {frames: [] for frames in self.lengths}
        checked: dict[int, list[tuple[Situation, list[IndexHit]]]] = {f: [] for f in self.lengths}
        for number, query in enumerate(self.queries):
            search = GrowingSearch(self.index, self.config.k, query.match_id)
            for frames in range(first, last + 1):
                part = _cut_queries([query], frames, self.all_teams)[0]
                start = time.perf_counter()
                hits, stats = search.search_with_stats(part)
                latency = time.perf_counter() - start
                updates.append(_update(built.size, number, frames, latency, stats, search.tables))
                if frames in latencies:
                    latencies[frames].append(latency)
                    searches[frames].append(stats)
                    if number < self.config.verify:
                        checked[frames].append((part, hits))
        return [
            _size_result(
                built,
                frames,
                latencies[frames],
                searches[frames],
                len(checked[frames]),
                self._exact(frames, checked[frames], say),
            )
            for frames in self.lengths
        ]

    def _warm_up(self) -> None:
        """Compile the kernels before anything is timed: a few updates of one query."""

        query = self.queries[0]
        search = GrowingSearch(self.index, self.config.k, query.match_id)
        for frames in range(self.lengths[0], min(self.lengths[0] + 2, self.lengths[-1]) + 1):
            search.search(_cut_queries([query], frames, self.all_teams)[0])

    def _exact(
        self,
        frames: int,
        checked: list[tuple[Situation, list[IndexHit]]],
        say: Callable[[str], None],
    ) -> bool:
        """Whether each checked update found exactly what an exhaustive search of the
        index cut to ``frames`` frames finds."""

        identical = True
        for part, hits in checked:
            say(f"verifying {part.match_id}/{part.id} against every candidate")
            expected = self.index.prefix(frames).exhaustive_search(
                part, self.config.k, part.match_id
            )
            identical &= hits == expected
        return identical


def _update(
    size: int, number: int, frames: int, latency: float, stats: GrowingSearchStats, tables: int
) -> GrowingUpdate:
    return GrowingUpdate(
        size=size,
        query=number,
        frames=frames,
        latency_ms=latency * 1e3,
        bound_ms=stats.bound_seconds * 1e3,
        refine_ms=stats.refine_seconds * 1e3,
        scored=stats.scored,
        started=stats.started,
        tables=tables,
    )


def _size_result(
    built: BuiltIndex,
    frames: int,
    latencies: list[float],
    searches: list[IndexSearchStats],
    verified: int,
    identical: bool,
) -> SizeResult:
    """One row of results: a corpus size's index, and its searches of one query length
    summarised."""

    bounded = [
        search.candidates if search.bounded is None else search.bounded for search in searches
    ]
    pruned = [search.pruned_fraction for search in searches]
    return SizeResult(
        size=built.size,
        frames=frames,
        real=built.real,
        augmented=built.size - built.real,
        build_seconds=built.build_seconds,
        index_bytes=built.index_bytes,
        latency_ms_median=float(np.median(latencies)) * 1e3,
        latency_ms_p95=float(np.percentile(latencies, 95)) * 1e3,
        latency_ms_max=float(np.max(latencies)) * 1e3,
        bound_ms_median=float(np.median([search.bound_seconds for search in searches])) * 1e3,
        refine_ms_median=float(np.median([search.refine_seconds for search in searches])) * 1e3,
        scored_median=float(np.median([search.scored for search in searches])),
        pruned_fraction_median=float(np.median(pruned)),
        pruned_fraction_min=float(np.min(pruned)),
        verified=verified,
        verified_identical=identical,
        bounded_median=float(np.median(bounded)),
    )


def _seconds(frames: int) -> str:
    """A query length in frames, as seconds."""

    return f"{round(frames * FRAME_SECONDS, 3):g}"


def format_results(result: BenchmarkResult) -> str:
    header = (
        f"{'size':>10} {'query s':>8} {'augmented':>10} {'build s':>8} {'index MB':>9} "
        f"{'median ms':>10} {'p95 ms':>8} {'max ms':>8} {'bound ms':>9} {'refine ms':>10} "
        f"{'scored':>8} {'pruned':>7}  exact"
    )
    lines = [header]
    for row in result.sizes:
        exact = f"{row.verified}/{row.verified} identical" if row.verified_identical else "MISMATCH"
        lines.append(
            f"{row.size:>10,} {_seconds(row.frames):>8} {row.augmented:>10,} "
            f"{row.build_seconds:>8.1f} {row.index_bytes / 1e6:>9.0f} "
            f"{row.latency_ms_median:>10.1f} {row.latency_ms_p95:>8.1f} "
            f"{row.latency_ms_max:>8.1f} {row.bound_ms_median:>9.1f} "
            f"{row.refine_ms_median:>10.1f} {row.scored_median:>8.0f} "
            f"{row.pruned_fraction_median:>7.1%}  {exact}"
        )
    return "\n".join(lines)


def write_benchmark(result: BenchmarkResult, output_dir: Path) -> list[Path]:
    """``results.csv`` (one row per size and query length) and ``run.json`` (settings,
    hardware, results); for a growing search also ``updates.csv``, one row per update."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(size_result) for size_result in result.sizes]
    csv_path = output_dir / "results.csv"
    _write_csv(csv_path, list(SizeResult.__dataclass_fields__), rows)
    written = [csv_path]
    if result.updates:
        updates_path = output_dir / "updates.csv"
        updates = [asdict(update) for update in result.updates]
        _write_csv(updates_path, list(GrowingUpdate.__dataclass_fields__), updates)
        written.append(updates_path)
    json_path = output_dir / "run.json"
    record = {
        "config": asdict(result.config),
        "hardware": result.hardware,
        "results": rows,
        "note": "augmented situations: speed and pruning only, never quality (D15)",
    }
    json_path.write_text(json.dumps(record, indent=2) + "\n")
    return [*written, json_path]


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
