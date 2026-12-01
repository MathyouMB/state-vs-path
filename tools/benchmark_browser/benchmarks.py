"""What the browser serves: the benchmarks on disk and each one's files.

``stratalign benchmark`` writes each **benchmark** into its own timestamped folder under
``outputs/benchmarks/`` (D17), holding ``results.csv`` (one row per corpus size and query
length), ``run.json`` (settings, hardware and the same results) and ``benchmark.json`` (the
record: status, start and end time, command, git commit, versions, settings, method,
hardware and a per-size summary; written by ``evaluation.folders``).

``Benchmarks`` is pointed at either:

- a folder of benchmarks (``outputs/benchmarks``, or the older ``outputs/benchmark`` whose
  subfolders ``ball/`` and ``multi_agent/`` have no ``benchmark.json``): every folder
  directly inside it with a ``benchmark.json`` or a ``results.csv`` is a benchmark, newest
  first, and its ID is the folder name; or
- a single benchmark's folder (one with its own ``results.csv`` or ``benchmark.json``).

Everything here is plain data (dicts, lists, paths), so the HTTP layer in ``server.py``
only routes and encodes.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

RESULTS = "results.csv"
RUN_RECORD = "run.json"
BENCHMARK_RECORD = "benchmark.json"  # written by evaluation.folders (D17)

METHOD_NAMES = {
    "ball": "Ball only",
    "multi_agent": "Multi-agent",
    "interaction": "Interaction",
    "end_state": "End state",
}


class UnknownBenchmarkError(KeyError):
    """No benchmark with that ID."""


@dataclass(frozen=True)
class Benchmark:
    """One benchmark folder: its ID (the folder name), path and records."""

    benchmark_id: str
    path: Path
    record: dict[str, Any] | None  # benchmark.json, if any
    run: dict[str, Any] | None  # run.json, if any

    @property
    def label(self) -> str:
        """The benchmark's ``--name`` if it has one, else its folder name."""

        name = (self.record or {}).get("name")
        return str(name) if name else self.benchmark_id

    @property
    def config(self) -> dict[str, Any]:
        """Its settings: from ``benchmark.json``, else ``run.json``."""

        config = (self.record or {}).get("config") or (self.run or {}).get("config") or {}
        return dict(config)

    @property
    def method(self) -> str | None:
        method = (self.record or {}).get("method") or self.config.get("method")
        return str(method) if method else None

    @property
    def growing(self) -> bool:
        """Whether it followed each query a frame at a time (``--growing``, D37)."""

        return bool(self.config.get("growing"))

    @property
    def started_at(self) -> str:
        """When it started: from ``benchmark.json``, else when its results were written."""

        started = (self.record or {}).get("started_at")
        if started:
            return str(started)
        results = self.path / RESULTS
        source = results if results.is_file() else self.path
        return datetime.fromtimestamp(source.stat().st_mtime).astimezone().isoformat("T", "seconds")


def _cell(value: str) -> str | int | float | bool | None:
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError:
        return value
    return number if math.isfinite(number) else None  # JSON has no NaN


def read_results(path: Path) -> list[dict[str, str | int | float | bool | None]]:
    """The rows of ``results.csv``, numbers and booleans parsed, sorted by corpus size and
    then query length (``frames``, which older benchmarks do not have: their queries were
    all whole situations)."""

    with path.open(newline="") as csv_file:
        rows = [
            {column: _cell(value) for column, value in row.items()}
            for row in csv.DictReader(csv_file)
        ]

    def size_then_length(row: dict[str, Any]) -> tuple[float, float]:
        size, frames = row.get("size"), row.get("frames")
        return (
            float(size) if isinstance(size, int | float) else math.inf,
            float(frames) if isinstance(frames, int | float) else math.inf,
        )

    return sorted(rows, key=size_then_length)


def summary(benchmark: Benchmark, results: list[dict[str, Any]]) -> dict[str, Any]:
    """What the sidebar shows about a benchmark."""

    record = benchmark.record or {}
    git = record.get("git") or {}
    hardware = record.get("hardware") or (benchmark.run or {}).get("hardware") or {}
    largest = results[-1] if results else None
    return {
        "id": benchmark.benchmark_id,
        "label": benchmark.label,
        "name": record.get("name"),
        "status": record.get("status"),
        "started_at": benchmark.started_at,
        "duration_seconds": record.get("duration_seconds"),
        "method": benchmark.method,
        "method_label": METHOD_NAMES.get(benchmark.method or "", benchmark.method),
        "growing": benchmark.growing,
        "sizes": list(dict.fromkeys(row.get("size") for row in results)),
        "lengths": sorted({row["frames"] for row in results if row.get("frames") is not None}),
        "cpu": hardware.get("cpu"),
        "commit": git.get("commit"),
        "dirty": git.get("dirty"),
        "error": record.get("error"),
        "has_record": benchmark.record is not None,
        "largest": (
            {
                "size": largest.get("size"),
                "latency_ms_median": largest.get("latency_ms_median"),
                "latency_ms_p95": largest.get("latency_ms_p95"),
            }
            if largest
            else None
        ),
        "exact": all(bool(row.get("verified_identical")) for row in results) if results else None,
    }


class Benchmarks:
    """The benchmarks ``stratalign benchmark`` wrote: a folder of them, or a single one.

    Nothing is cached: the files are small, and a new benchmark shows up on the next
    request.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    @property
    def single(self) -> bool:
        """True when the folder is one benchmark rather than a folder of them."""

        return (self.root / RESULTS).is_file() or (self.root / BENCHMARK_RECORD).is_file()

    def benchmarks(self) -> list[Benchmark]:
        """Every benchmark, newest first (by start time, then folder name)."""

        root = self.root
        if not root.is_dir():
            return []
        folders = (
            [root]
            if self.single
            else [
                folder
                for folder in root.iterdir()
                if folder.is_dir()
                and ((folder / BENCHMARK_RECORD).is_file() or (folder / RESULTS).is_file())
            ]
        )
        found = [
            Benchmark(
                folder.name, folder, _json(folder / BENCHMARK_RECORD), _json(folder / RUN_RECORD)
            )
            for folder in folders
        ]

        def newest_first(benchmark: Benchmark) -> tuple[str, str]:
            return (benchmark.started_at, benchmark.benchmark_id)

        return sorted(found, key=newest_first, reverse=True)

    def _find(self, benchmark_id: str) -> Benchmark:
        # Look the benchmark up in the listing rather than joining the name into a path, so
        # a request can only ever reach a folder that benchmarks() found.
        for benchmark in self.benchmarks():
            if benchmark.benchmark_id == benchmark_id:
                return benchmark
        raise UnknownBenchmarkError(benchmark_id)

    def listing(self) -> list[dict[str, Any]]:
        """Every benchmark, newest first, with enough to describe it in the sidebar."""

        return [summary(benchmark, _results(benchmark.path)) for benchmark in self.benchmarks()]

    def benchmark(self, benchmark_id: str) -> dict[str, Any]:
        """One benchmark's results (``[]`` while it is still running) and records."""

        benchmark = self._find(benchmark_id)
        results = _results(benchmark.path)
        return {
            **summary(benchmark, results),
            "path": str(benchmark.path),
            "results": results,
            "record": benchmark.record,
            "run": benchmark.run,
        }


def _results(folder: Path) -> list[dict[str, Any]]:
    path = folder / RESULTS
    return read_results(path) if path.is_file() else []


def _json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text())
    return record
