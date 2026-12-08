import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from benchmark_browser.benchmarks import Benchmarks
from evaluation import BenchmarkConfig, SizeResult, run_benchmark
from run_records import (
    BENCHMARK_FILE,
    COMPLETE,
    finish_record,
    hardware_info,
    start_record,
    write_benchmark,
    write_record,
)
from soccer_situation_domain import Situation, TrackingSequence

N = 20


def players(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-25, 25, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (N, 10, 2)), axis=0)
    return np.concatenate([np.tile([keeper_x, 0.0], (N, 1, 1)), outfield], axis=1)


def real_situations(count: int = 40) -> tuple[list[Situation], dict[tuple[str, str], str]]:
    out = []
    for i in range(count):
        rng = np.random.default_rng(i)
        tracking = TrackingSequence(
            timestamps=np.asarray(np.arange(N) * 0.04, dtype=np.float64),
            ball=np.cumsum(rng.normal(0, 1.0, (N, 2)), axis=0),
            home_players=players(rng, -48.0),
            away_players=players(rng, 48.0),
        )
        out.append(Situation(f"s{i}", f"m{i % 4}", 1, tracking))
    return out, {(s.match_id, s.id): "Home" for s in out}


def test_growing_updates_are_written_one_per_row(tmp_path: Path) -> None:
    situations, teams = real_situations(10)
    config = BenchmarkConfig("ball", (10,), 2, 3, 1, prefix_frames=(15, N), growing=True)
    result = run_benchmark(situations, teams, config)

    written = write_benchmark(result, hardware_info(), tmp_path / "out")
    with written[1].open() as handle:
        updates = list(csv.DictReader(handle))

    assert [p.name for p in written] == ["results.csv", "updates.csv", "run.json"]
    assert [int(u["frames"]) for u in updates] == list(range(15, N + 1)) * 2
    assert json.loads(written[2].read_text())["config"]["growing"] is True


def test_results_are_written_with_the_hardware(tmp_path: Path) -> None:
    situations, teams = real_situations(10)
    result = run_benchmark(situations, teams, BenchmarkConfig("ball", (10, 25), 2, 3, 1))

    written = write_benchmark(result, hardware_info(), tmp_path / "out")
    with written[0].open() as handle:
        rows = list(csv.DictReader(handle))
    record = json.loads(written[1].read_text())

    assert [p.name for p in written] == ["results.csv", "run.json"]
    assert [int(r["size"]) for r in rows] == [10, 25]
    assert record["config"]["method"] == "ball"
    assert record["hardware"]["threads_per_query"] == 1
    assert "D15" in record["note"]


def test_hardware_info_names_the_machine() -> None:
    info = hardware_info()

    assert info["cpu"] and info["cores"] >= 1 and info["numba"]


def test_the_benchmark_browser_reads_back_what_was_written(tmp_path: Path) -> None:
    situations, teams = real_situations(12)
    config = BenchmarkConfig("ball", (12, 30), 3, 3, 1)
    result = run_benchmark(situations, teams, config)
    hardware = hardware_info()
    folder = tmp_path / "2026-12-08_10-00-00_small"
    record = start_record(
        folder,
        name="Small",
        command="stratalign benchmark --method ball",
        corpus_dir=tmp_path,
        datasets=["metrica"],
        config=config,
        git=None,
    )
    write_benchmark(result, hardware, folder)
    write_record(folder, finish_record({**record, "method": "ball"}, COMPLETE), BENCHMARK_FILE)

    (listed,) = Benchmarks(tmp_path).listing()
    benchmark = Benchmarks(tmp_path).benchmark(listed["id"])

    assert (listed["label"], listed["status"], listed["method"]) == ("Small", "complete", "ball")
    assert (listed["sizes"], listed["lengths"], listed["exact"]) == ([12, 30], [N], True)
    assert listed["cpu"] == hardware["cpu"]
    assert listed["largest"]["latency_ms_median"] == result.sizes[-1].latency_ms_median
    assert set(benchmark["results"][0]) == {field.name for field in fields(SizeResult)}
