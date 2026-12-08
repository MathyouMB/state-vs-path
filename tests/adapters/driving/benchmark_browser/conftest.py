"""Shared fixtures for the benchmark browser tests: benchmark folders on disk."""

import json
from pathlib import Path
from typing import Any

import pytest

RESULTS = """size,real,augmented,build_seconds,index_bytes,latency_ms_median,latency_ms_p95,latency_ms_max,bound_ms_median,refine_ms_median,scored_median,pruned_fraction_median,pruned_fraction_min,verified,verified_identical
100000,5831,94169,27.0,1300000000,91.5,110.7,117.1,82.6,8.5,90.0,0.999,0.998,3,True
10000,5831,4169,2.0,130000000,13.1,16.4,19.1,9.1,4.0,52.0,0.995,0.99,3,True
"""

RUN: dict[str, Any] = {
    "config": {"method": "multi_agent", "sizes": [10000, 100000], "queries": 50, "k": 20},
    "hardware": {"cpu": "Apple M4 Max", "cores": 16, "threads_per_query": 1},
    "results": [],
}


def record(name: str | None, started: str, **extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": name,
        "status": "complete",
        "started_at": started,
        "finished_at": started,
        "duration_seconds": 12.5,
        "command": "stratalign benchmark",
        "git": {"commit": "abc123def4567890", "branch": "master", "dirty": False},
        "versions": {"python": "3.13.0"},
        "datasets": ["metrica"],
        "config": RUN["config"],
        "method": "multi_agent",
        "hardware": RUN["hardware"],
        "error": None,
        **extra,
    }


def write_benchmark(
    folder: Path, record_: dict[str, Any] | None, results: str | None = RESULTS
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    if results is not None:
        (folder / "results.csv").write_text(results)
        (folder / "run.json").write_text(json.dumps(RUN))
    if record_ is not None:
        (folder / "benchmark.json").write_text(json.dumps(record_))
    return folder


@pytest.fixture
def benchmarks_dir(tmp_path: Path) -> Path:
    """Two finished benchmarks, one still running (no results yet), and a folder that is
    not a benchmark."""

    root = tmp_path / "benchmarks"
    write_benchmark(root / "2026-11-28_09-00-00", record(None, "2026-11-28T09:00:00-05:00"))
    write_benchmark(root / "2026-11-28_10-00-00_m4", record("m4", "2026-11-28T10:00:00-05:00"))
    running = record(None, "2026-11-28T11:00:00-05:00", status="running", finished_at=None)
    write_benchmark(root / "2026-11-28_11-00-00", running, results=None)
    (root / "notes").mkdir()
    return root
