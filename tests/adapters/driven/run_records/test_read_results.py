from dataclasses import replace
from pathlib import Path

import pytest

from evaluation import BenchmarkConfig, BenchmarkResult, SizeResult, evaluate
from run_records import (
    hardware_info,
    read_comparisons,
    read_fold_parameters,
    read_latencies,
    read_run,
    read_scores,
    write_benchmark,
    write_result,
)

from .test_evaluation_files import SMALL, corpus

FITTED = {"end_state_dtw": {"A": {"scale:ball_x": 23.0}, "B": {"scale:ball_x": 22.0}}}


def size_result(size: int, latency_ms: float) -> SizeResult:
    return SizeResult(
        size=size,
        frames=125,
        real=size,
        augmented=0,
        build_seconds=1.5,
        index_bytes=1000,
        latency_ms_median=latency_ms,
        latency_ms_p95=latency_ms * 2,
        latency_ms_max=latency_ms * 3,
        bound_ms_median=0.1,
        refine_ms_median=0.2,
        scored_median=10,
        pruned_fraction_median=0.9,
        pruned_fraction_min=0.8,
        verified=1,
        verified_identical=True,
        bounded_median=100,
    )


def test_an_evaluation_run_reads_back_as_it_was_written(tmp_path: Path) -> None:
    result = replace(evaluate(corpus(), SMALL), fold_parameters=FITTED)
    write_result(result, None, tmp_path)

    scores = read_scores(tmp_path)
    comparisons = read_comparisons(tmp_path)
    fitted = read_fold_parameters(tmp_path)
    run = read_run(tmp_path)

    final_third = result.targets["final_third"]
    ball = next(r for r in scores if (r.target, r.method, r.k) == ("final_third", "ball", 3))
    assert ball.brier == pytest.approx(final_third.by_k[3]["ball"].brier.mean())
    assert ball.n == len(final_third.by_k[3]["ball"].brier)
    assert next(r for r in scores if r.method == "base_rate").k is None
    assert len(comparisons) == len(result.targets) * 2  # ball vs base rate, two metrics
    assert {(r.held_out_match, r.value) for r in fitted} == {("A", 23.0), ("B", 22.0)}
    assert run["config"]["k"] == 3


def test_a_run_without_fold_parameters_has_none(tmp_path: Path) -> None:
    write_result(evaluate(corpus(), SMALL), None, tmp_path)

    fitted = read_fold_parameters(tmp_path)

    assert fitted == []
    assert not (tmp_path / "fold_parameters.csv").exists()


def test_a_benchmarks_latencies_carry_its_method_and_threads(tmp_path: Path) -> None:
    config = BenchmarkConfig(method="end_state_dtw", sizes=(10, 100), threads=2)
    result = BenchmarkResult(config, [size_result(10, 1.0), size_result(100, 4.0)])
    write_benchmark(result, hardware_info(2), tmp_path)

    latencies = read_latencies(tmp_path)

    assert [(r.method, r.size, r.latency_ms_median, r.threads) for r in latencies] == [
        ("end_state_dtw", 10, 1.0, 2),
        ("end_state_dtw", 100, 4.0, 2),
    ]


def test_a_benchmark_of_prefixes_has_no_whole_query_latencies(tmp_path: Path) -> None:
    config = BenchmarkConfig(method="ball", sizes=(10,), prefix_frames=(25,))
    write_benchmark(BenchmarkResult(config, [size_result(10, 1.0)]), hardware_info(), tmp_path)

    latencies = read_latencies(tmp_path)

    assert latencies == []
