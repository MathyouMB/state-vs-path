"""``stratalign benchmark``: exact k-NN speed and pruning as the corpus grows (P4-b).

    stratalign benchmark                                   # multi_agent at 10^4, 10^5, 10^6
    stratalign benchmark --method ball --sizes 10000 100000
    stratalign benchmark --method interaction --threads 12
    stratalign benchmark --index clustered --threads 12        # ClusteredFeatureIndex
    stratalign benchmark --index signatures --prefix-seconds 1 2 3 4 5   # PrefixSignatureIndex
    stratalign benchmark --datasets metrica idsse --sizes 5000 --queries 10
    stratalign benchmark --prefix-seconds 1 2 3 4 5 --queries-from outputs/synthetic
    stratalign benchmark --prefix-seconds 1 2 3 4 5 --growing     # GrowingSearch updates

Reads the prepared corpus, grows it with augmented variants of its situations (speed
only, never quality: docs/decisions.md, D15) and times ``FeatureIndex`` searches at each
size. ``--prefix-seconds`` searches the queries cut to each length, as the live search
does, and ``--queries-from`` draws them from other prepared matches, such as Google
Research Football games, which are never indexed (D35). ``--growing`` follows each query
a frame at a time instead, updating a ``GrowingSearch`` (D37). The work is done by
``evaluation.benchmark.speed``.

Each benchmark goes into a new timestamped folder, as evaluations do (D16, D17)::

    outputs/benchmarks/2026-11-28_10-15-02/           (``--name m4`` adds ``_m4``)
        benchmark.json                                status, times, command, git, settings
        results.csv, run.json                         one row per size; hardware and results
        updates.csv                                   with --growing: one row per update

``benchmark.json`` is the same record as an evaluation's ``evaluation.json``
(``run_records``), with the benchmark's settings as ``config``, plus the method,
the hardware and a per-size summary. ``--output-dir`` writes into one exact folder instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from distance_similarity_functions import max_threads
from evaluation import (
    DEFAULT_SIZES,
    INDEX_KINDS,
    METHOD_NAMES,
    BenchmarkConfig,
    BenchmarkResult,
    format_results,
    load_query_pool,
    run_benchmark,
)
from precedent_search import PREFIX_FRAMES
from prepared_corpus import PreparedCorpus
from run_records import (
    BENCHMARK_FILE,
    COMPLETE,
    FAILED,
    INTERRUPTED,
    finish_record,
    git_state,
    hardware_info,
    start_record,
    write_benchmark,
    write_record,
)
from situation_corpus import CORPUS_DATASETS, load_corpus
from soccer_situation_domain import FRAME_SECONDS, PREFIX_SECONDS

from .prepare import DEFAULT_CORPUS_DIR
from .run_folders import command_line, output_folder

DEFAULT_RUNS_DIR = Path("outputs") / "benchmarks"


def add_parser(commands: Any) -> None:
    """Register ``benchmark`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "benchmark",
        help="time exact k-NN search on corpora grown to 10^5-10^6 situations",
        description=(
            "Grow the corpus with augmented situations (speed only, D15) and time exact "
            "FeatureIndex searches at each size, checking a few against exhaustive search."
        ),
    )

    _add_corpus_options(parser)
    _add_timing_options(parser)
    _add_output_options(parser)
    parser.set_defaults(run=run)


def _add_corpus_options(parser: argparse.ArgumentParser) -> None:
    """The prepared corpus, and the datasets whose situations seed the grown corpora."""

    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(CORPUS_DATASETS),
        default=list(CORPUS_DATASETS),
        help="datasets whose situations seed the corpus (default: all)",
    )

    parser.add_argument(
        "--queries-from",
        type=Path,
        help=(
            "draw the queries from the prepared matches in this folder instead of the "
            "corpus, e.g. outputs/synthetic for Google Research Football games (D35); "
            "they are only ever queries, never indexed"
        ),
    )


def _add_timing_options(parser: argparse.ArgumentParser) -> None:
    """What is timed and how: the distance, corpus sizes, queries, k, exhaustive checks,
    threads, kind of index and seed."""

    parser.add_argument(
        "--method",
        choices=list(METHOD_NAMES),
        default=BenchmarkConfig.method,
        help=f"distance to search with (default: {BenchmarkConfig.method})",
    )

    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help=f"corpus sizes (default: {' '.join(map(str, DEFAULT_SIZES))})",
    )

    parser.add_argument(
        "--queries",
        type=int,
        default=BenchmarkConfig.queries,
        help=(
            "situations timed as queries; with --queries-from, drawn from as many of its "
            f"matches (default: {BenchmarkConfig.queries})"
        ),
    )

    parser.add_argument(
        "--prefix-seconds",
        type=float,
        nargs="+",
        help=(
            "search the queries cut to each of these lengths, as the live search searches "
            "a possession in progress, e.g. 1 2 3 4 5 (default: the whole 5 s only)"
        ),
    )

    parser.add_argument(
        "--growing",
        action="store_true",
        help=(
            "follow each query a frame at a time from the first --prefix-seconds length to "
            "the last, updating its answer instead of searching again (D37); each length's "
            "row times the updates that reach it (not for end_state)"
        ),
    )

    parser.add_argument(
        "--k",
        type=int,
        default=BenchmarkConfig.k,
        help=f"neighbours (default: {BenchmarkConfig.k})",
    )

    parser.add_argument(
        "--verify",
        type=int,
        default=BenchmarkConfig.verify,
        help=(
            "queries per size also checked against an exhaustive search "
            f"(default: {BenchmarkConfig.verify})"
        ),
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=BenchmarkConfig.threads,
        help=(
            "threads for bounding each query; results are identical for any value "
            f"(default: {BenchmarkConfig.threads}, at most {max_threads()})"
        ),
    )

    parser.add_argument(
        "--index",
        choices=list(INDEX_KINDS),
        default=BenchmarkConfig.index,
        help=(
            "flat: bound every stored situation; clustered: skip boxes of similar situations "
            "first; signatures: the same boxes, ordered by prefix signatures for queries that "
            f"are only a prefix so far, D38 (results are identical; default: {BenchmarkConfig.index})"
        ),
    )

    parser.add_argument(
        "--seed", type=int, default=BenchmarkConfig.seed, help="augmentation and query seed"
    )


def _add_output_options(parser: argparse.ArgumentParser) -> None:
    """The folder the benchmark goes into."""

    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=(
            "where benchmarks are kept; each gets a new timestamped folder in it "
            f"(default: {DEFAULT_RUNS_DIR})"
        ),
    )

    parser.add_argument(
        "--name", help="a short label, added to the folder name and saved in benchmark.json"
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="write into exactly this folder instead of a new one under --runs-dir",
    )


def to_config(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        method=args.method,
        sizes=tuple(args.sizes),
        queries=args.queries,
        k=args.k,
        verify=args.verify,
        seed=args.seed,
        threads=args.threads,
        index=args.index,
        prefix_frames=prefix_frames(args.prefix_seconds or []),
        growing=args.growing,
    )


def prefix_frames(seconds: list[float]) -> tuple[int, ...]:
    """Query lengths in seconds as frames, distinct and in increasing order, none longer
    than a situation."""

    frames = tuple(sorted({round(length / FRAME_SECONDS) for length in seconds}))
    if frames and frames[-1] > PREFIX_FRAMES:
        raise ValueError(f"--prefix-seconds: at most {PREFIX_SECONDS:g} s, a situation's length")

    return frames


def summary(result: BenchmarkResult) -> list[dict[str, Any]]:
    """Per size and query length, the headline numbers, for ``benchmark.json``."""

    return [
        {
            "size": size.size,
            "frames": size.frames,
            "latency_ms_median": round(size.latency_ms_median, 1),
            "latency_ms_p95": round(size.latency_ms_p95, 1),
            "latency_ms_max": round(size.latency_ms_max, 1),
            "pruned_fraction_median": round(size.pruned_fraction_median, 4),
            "verified": size.verified,
            "verified_identical": size.verified_identical,
        }
        for size in result.sizes
    ]


def _start_benchmark(
    args: argparse.Namespace, config: BenchmarkConfig
) -> tuple[Path, dict[str, Any]]:
    """The benchmark's folder and its record, written there with the status ``running``."""

    folder = output_folder(args)
    record = start_record(
        folder,
        name=args.name,
        command=command_line(args, "benchmark"),
        corpus_dir=args.corpus,
        datasets=args.datasets,
        config=config,
        git=git_state(),
    )

    record["method"] = config.method
    record["queries_from"] = None if args.queries_from is None else str(args.queries_from)
    write_record(folder, record, BENCHMARK_FILE)

    print(f"Writing this benchmark to {folder}\n")
    if record["git"] and record["git"]["dirty"]:
        print("  note: the working tree has uncommitted changes (recorded in benchmark.json)\n")

    return folder, record


def _print_results(config: BenchmarkConfig, result: BenchmarkResult, cpu: str) -> None:
    """The settings and machine the benchmark ran with, then its table of results."""

    threads = "one thread" if config.threads == 1 else f"{config.threads} threads"
    print(f"\n{config.method}, k={config.k}, {config.queries} queries, {threads} ({cpu})")
    if config.growing:
        print("Growing: each row times the updates reaching its length; the first one starts.")

    print(format_results(result))


def run(args: argparse.Namespace) -> int:
    config = to_config(args)  # validate the settings before any slow work

    print(f"Loading the prepared corpus ({', '.join(args.datasets)}) from {args.corpus}")
    corpus = load_corpus(PreparedCorpus(args.corpus), args.datasets)
    print(f"{len(corpus.situations)} real situations from {len(corpus.matches)} matches")

    query_pool = None
    if args.queries_from is not None:
        print(f"Drawing {config.queries} matches to take the queries from, in {args.queries_from}")
        query_pool = load_query_pool(PreparedCorpus(args.queries_from), config.queries, config.seed)
        pool_size = f"{len(query_pool.situations)} situations from {len(query_pool.matches)}"
        print(f"{pool_size} matches to draw the queries from (never indexed, D35)")

    folder, record = _start_benchmark(args, config)
    try:
        hardware = hardware_info(config.threads)
        result = run_benchmark(
            list(corpus.situations),
            corpus.teams,
            config,
            on_progress=print,
            query_pool=query_pool,
        )

        written = write_benchmark(result, hardware, folder)
    except KeyboardInterrupt:
        write_record(folder, finish_record(record, INTERRUPTED), BENCHMARK_FILE)
        raise
    except BaseException as error:
        failed = finish_record(record, FAILED, f"{type(error).__name__}: {error}")
        write_record(folder, failed, BENCHMARK_FILE)
        raise

    record = {**record, "hardware": hardware, "results": summary(result)}
    write_record(folder, finish_record(record, COMPLETE), BENCHMARK_FILE)
    _print_results(config, result, hardware["cpu"])
    print(f"\nSaved {', '.join(path.name for path in written)} and {BENCHMARK_FILE} to {folder}")
    return 0
