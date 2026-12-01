"""Speed and pruning of exact k-NN search as the corpus grows (P4-b exit criterion).

``run_benchmark(situations, teams, config)`` builds a ``FeatureIndex`` (or, with
``config.index == "clustered"``, a ``ClusteredFeatureIndex``) over corpora of
increasing size: the real situations, then augmented variants of them
(``augmentation.augmented_corpus``; speed only, never quality, D15). Each corpus
is searched with the same real queries, each query excluding its own match (as
the evaluation does), and the following are recorded:

- build time and index memory;
- per-query latency (median, 95th percentile, max), split into bounding and refining;
- how many candidates were scored exactly (pruning);
- for the first ``verify`` queries, whether the result equals an exhaustive search
  (every candidate scored), which is the "no false dismissals" check at scale.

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

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.base import GroupedCostDistance
from distance_similarity_functions.dtw.threads import check_threads
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from nearest_neighbor_retrieval_algorithms.clustered_index import ClusteredFeatureIndex
from nearest_neighbor_retrieval_algorithms.feature_index import FeatureIndex, IndexSearchStats
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

from .augmentation import augmented_corpus

BenchmarkMethod = Literal["ball", "multi_agent", "interaction", "end_state"]
METHOD_NAMES: tuple[BenchmarkMethod, ...] = ("ball", "multi_agent", "interaction", "end_state")
DEFAULT_SIZES = (10_000, 100_000, 1_000_000)
IndexKind = Literal["flat", "clustered"]
INDEX_KINDS: tuple[IndexKind, ...] = ("flat", "clustered")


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
    k: int = 20  # the primary k (D6)
    verify: int = 3  # queries also checked against an exhaustive search, per size
    seed: int = 0
    threads: int = 1  # threads for bounding each query (results are the same for any)
    index: IndexKind = "flat"  # FeatureIndex, or ClusteredFeatureIndex (identical results)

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
        check_threads(self.threads)


@dataclass(frozen=True)
class SizeResult:
    size: int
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
class BenchmarkResult:
    config: BenchmarkConfig
    hardware: dict[str, Any]
    sizes: list[SizeResult] = field(default_factory=list)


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


def run_benchmark(
    situations: Sequence[Situation],
    teams: Mapping[SituationKey, str],
    config: BenchmarkConfig,
    on_progress: Callable[[str], None] | None = None,
) -> BenchmarkResult:
    """Benchmark ``config.method`` at every size in ``config.sizes`` (see module docstring).

    ``situations`` are real, oriented situations and ``teams`` their possessing teams.
    """

    def say(message: str) -> None:
        if on_progress is not None:
            on_progress(message)

    queries = _pick_queries(situations, config)
    all_teams: dict[SituationKey, str] = dict(teams)  # grows with the augmented situations
    distance = benchmark_distance(config.method, all_teams)
    result = BenchmarkResult(config, hardware_info(config.threads))

    for size in config.sizes:
        say(f"size {size:,}: building the index")
        index, build_seconds = _build_index(distance, situations, teams, all_teams, size, config)
        say(f"size {size:,}: built in {build_seconds:.1f}s; searching {len(queries)} queries")
        latencies, searches = _time_searches(index, queries, config.k)

        identical = True
        for query in queries[: config.verify]:
            say(f"size {size:,}: verifying {query.match_id}/{query.id} against every candidate")
            fast = index.search(query, config.k, exclude_match=query.match_id)
            identical &= fast == index.exhaustive_search(query, config.k, query.match_id)

        result.sizes.append(
            _size_result(
                size=size,
                real=min(size, len(situations)),
                build_seconds=build_seconds,
                index_bytes=index.nbytes,
                latencies=latencies,
                searches=searches,
                verified=min(config.verify, len(queries)),
                identical=identical,
            )
        )
        del index
    return result


def _pick_queries(situations: Sequence[Situation], config: BenchmarkConfig) -> list[Situation]:
    """``config.queries`` of the real situations (all of them if there are fewer), drawn
    without replacement with ``config.seed``."""

    rng = np.random.default_rng(config.seed)
    picks = rng.choice(len(situations), size=min(config.queries, len(situations)), replace=False)
    return [situations[int(i)] for i in picks]


def _build_index(
    distance: GroupedCostDistance,
    situations: Sequence[Situation],
    teams: Mapping[SituationKey, str],
    all_teams: dict[SituationKey, str],
    size: int,
    config: BenchmarkConfig,
) -> tuple[FeatureIndex, float]:
    """An index of ``size`` situations (the real ones, then augmented variants), and the
    seconds it took to build. Each variant's team is added to ``all_teams``, which the
    distance reads."""

    def corpus() -> Iterator[Situation]:
        for situation, team in augmented_corpus(situations, teams, size, config.seed):
            all_teams[situation_key(situation)] = team
            yield situation

    start = time.perf_counter()
    kind = ClusteredFeatureIndex if config.index == "clustered" else FeatureIndex
    index = kind.build(distance, corpus(), size=size, threads=config.threads)
    return index, time.perf_counter() - start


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


def _size_result(
    *,
    size: int,
    real: int,
    build_seconds: float,
    index_bytes: int,
    latencies: list[float],
    searches: list[IndexSearchStats],
    verified: int,
    identical: bool,
) -> SizeResult:
    """One corpus size's row of results: its index, and its searches summarised."""

    bounded = [
        search.candidates if search.bounded is None else search.bounded for search in searches
    ]
    pruned = [search.pruned_fraction for search in searches]
    return SizeResult(
        size=size,
        real=real,
        augmented=size - real,
        build_seconds=build_seconds,
        index_bytes=index_bytes,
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


def format_results(result: BenchmarkResult) -> str:
    header = (
        f"{'size':>10} {'augmented':>10} {'build s':>8} {'index MB':>9} {'median ms':>10} "
        f"{'p95 ms':>8} {'max ms':>8} {'bound ms':>9} {'refine ms':>10} {'scored':>8} "
        f"{'pruned':>7}  exact"
    )
    lines = [header]
    for row in result.sizes:
        exact = f"{row.verified}/{row.verified} identical" if row.verified_identical else "MISMATCH"
        lines.append(
            f"{row.size:>10,} {row.augmented:>10,} {row.build_seconds:>8.1f} "
            f"{row.index_bytes / 1e6:>9.0f} {row.latency_ms_median:>10.1f} "
            f"{row.latency_ms_p95:>8.1f} {row.latency_ms_max:>8.1f} {row.bound_ms_median:>9.1f} "
            f"{row.refine_ms_median:>10.1f} {row.scored_median:>8.0f} "
            f"{row.pruned_fraction_median:>7.1%}  {exact}"
        )
    return "\n".join(lines)


def write_benchmark(result: BenchmarkResult, output_dir: Path) -> list[Path]:
    """``results.csv`` (one row per size) and ``run.json`` (settings, hardware, results)."""

    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(size_result) for size_result in result.sizes]
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SizeResult.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / "run.json"
    record = {
        "config": asdict(result.config),
        "hardware": result.hardware,
        "results": rows,
        "note": "augmented situations: speed and pruning only, never quality (D15)",
    }
    json_path.write_text(json.dumps(record, indent=2) + "\n")
    return [csv_path, json_path]
