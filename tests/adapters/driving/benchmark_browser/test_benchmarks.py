import os
from pathlib import Path

import pytest

from benchmark_browser.benchmarks import Benchmarks, UnknownBenchmarkError, read_results

from .conftest import record, write_benchmark


def test_benchmarks_are_listed_newest_first_with_their_summary(benchmarks_dir: Path) -> None:
    listing = Benchmarks(benchmarks_dir).listing()
    running, named, plain = listing

    assert [b["id"] for b in listing] == [
        "2026-11-28_11-00-00",
        "2026-11-28_10-00-00_m4",
        "2026-11-28_09-00-00",
    ]
    assert (
        running["status"] == "running" and running["largest"] is None and running["exact"] is None
    )
    assert named["label"] == "m4" and plain["label"] == "2026-11-28_09-00-00"
    assert named["method"] == "multi_agent" and named["method_label"] == "Multi-agent"
    assert named["sizes"] == [10000, 100000]  # sorted by size, whatever the file order
    assert named["largest"] == {"size": 100000, "latency_ms_median": 91.5, "latency_ms_p95": 110.7}
    assert named["exact"] is True and named["cpu"] == "Apple M4 Max"
    assert named["commit"] == "abc123def4567890" and named["dirty"] is False


def test_one_benchmark_has_its_results_and_records(benchmarks_dir: Path) -> None:
    bench = Benchmarks(benchmarks_dir).benchmark("2026-11-28_10-00-00_m4")
    running = Benchmarks(benchmarks_dir).benchmark("2026-11-28_11-00-00")
    first = bench["results"][0]

    assert bench["path"] == str(benchmarks_dir / "2026-11-28_10-00-00_m4")
    assert first["size"] == 10000 and first["verified_identical"] is True
    assert isinstance(first["index_bytes"], int) and first["latency_ms_median"] == 13.1
    assert bench["record"]["name"] == "m4"
    assert bench["run"]["config"]["k"] == 20
    assert running["results"] == []


def test_an_older_benchmark_without_a_record_is_dated_by_its_results(tmp_path: Path) -> None:
    root = tmp_path / "benchmark"
    old = write_benchmark(root / "ball", None)
    newer = write_benchmark(root / "multi_agent", None)
    os.utime(old / "results.csv", (1_700_000_000, 1_700_000_000))
    os.utime(newer / "results.csv", (1_800_000_000, 1_800_000_000))

    listing = Benchmarks(root).listing()

    assert [b["id"] for b in listing] == ["multi_agent", "ball"]
    assert listing[0]["has_record"] is False and listing[0]["status"] is None
    assert listing[0]["method"] == "multi_agent"  # from run.json
    assert listing[0]["started_at"].startswith("2027-01-15")


def test_a_single_benchmark_folder(tmp_path: Path) -> None:
    folder = write_benchmark(tmp_path / "one", record("solo", "2026-11-28T09:00:00-05:00"))

    benchmarks = Benchmarks(folder)
    listing = benchmarks.listing()

    assert benchmarks.single
    assert [b["id"] for b in listing] == ["one"]


def test_unknown_or_outside_benchmarks_are_not_found(benchmarks_dir: Path) -> None:
    benchmarks = Benchmarks(benchmarks_dir)

    for name in ["notes", "..", "../benchmarks", "nope"]:
        with pytest.raises(UnknownBenchmarkError):
            benchmarks.benchmark(name)


def test_a_missing_folder_lists_no_benchmarks(benchmarks_dir: Path) -> None:
    listing = Benchmarks(benchmarks_dir / "missing").listing()

    assert listing == []


def test_a_benchmark_of_query_lengths_lists_each_size_once_and_its_lengths(
    tmp_path: Path,
) -> None:
    results = (
        "size,frames,latency_ms_median,latency_ms_p95,verified_identical\n"
        "100000,125,40.0,45.0,True\n10000,25,2.0,2.5,True\n"
        "100000,25,9.0,9.5,True\n10000,125,5.0,5.5,True\n"
    )
    write_benchmark(tmp_path / "2026-11-30_21-00-00", record(None, "2026-11-30T21:00:00-05:00"))
    (tmp_path / "2026-11-30_21-00-00" / "results.csv").write_text(results)

    summary = Benchmarks(tmp_path).listing()[0]
    rows = Benchmarks(tmp_path).benchmark("2026-11-30_21-00-00")["results"]

    assert summary["sizes"] == [10000, 100000] and summary["lengths"] == [25, 125]
    assert summary["largest"] == {"size": 100000, "latency_ms_median": 40.0, "latency_ms_p95": 45.0}
    assert [(r["size"], r["frames"]) for r in rows] == [
        (10000, 25),
        (10000, 125),
        (100000, 25),
        (100000, 125),
    ]


def test_a_growing_benchmark_is_listed_as_growing(tmp_path: Path) -> None:
    config = {**record(None, "2026-12-01T10:00:00-05:00")["config"], "growing": True}
    write_benchmark(
        tmp_path / "2026-12-01_10-00-00",
        record(None, "2026-12-01T10:00:00-05:00", config=config),
    )
    write_benchmark(tmp_path / "2026-11-30_10-00-00", record(None, "2026-11-30T10:00:00-05:00"))

    growing, fresh = Benchmarks(tmp_path).listing()

    assert growing["growing"] is True
    assert fresh["growing"] is False


def test_results_cells_are_parsed(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    path.write_text("size,latency_ms_median,verified_identical,note\n10,nan,False,x\n2,,True,\n")

    rows = read_results(path)

    assert rows == [
        {"size": 2, "latency_ms_median": None, "verified_identical": True, "note": None},
        {"size": 10, "latency_ms_median": None, "verified_identical": False, "note": "x"},
    ]
