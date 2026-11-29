import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.end_state import EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.benchmark.speed import (
    BenchmarkConfig,
    benchmark_distance,
    format_results,
    hardware_info,
    run_benchmark,
    write_benchmark,
)
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence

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


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction", "end_state"])
def test_benchmark_runs_every_size_and_verifies_exactness(method: str) -> None:
    situations, teams = real_situations()
    config = BenchmarkConfig(method=method, sizes=(30, 200), queries=6, k=5, verify=3)
    messages: list[str] = []
    frames, columns = {
        "ball": (N, 2),
        "multi_agent": (N, 13),
        "interaction": (N, 17),
        "end_state": (1, 37),
    }[method]

    result = run_benchmark(situations, teams, config, on_progress=messages.append)
    small, large = result.sizes

    assert [r.size for r in result.sizes] == [30, 200]
    assert (small.real, small.augmented) == (30, 0)
    assert (large.real, large.augmented) == (40, 160)
    for r in result.sizes:
        assert r.verified == 3 and r.verified_identical
        assert r.latency_ms_median > 0 and r.latency_ms_p95 <= r.latency_ms_max
        assert 0.0 <= r.pruned_fraction_min <= r.pruned_fraction_median <= 1.0
        assert r.index_bytes == r.size * frames * columns * 8
    assert any("verifying" in m for m in messages)
    assert "identical" in format_results(result)
    assert teams == {(s.match_id, s.id): "Home" for s in situations}  # input not changed


def test_results_are_written_with_the_hardware(tmp_path: Path) -> None:
    situations, teams = real_situations(10)
    result = run_benchmark(situations, teams, BenchmarkConfig("ball", (10, 25), 2, 3, 1))

    written = write_benchmark(result, tmp_path / "out")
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


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("ball", BallDTWDistance),
        ("multi_agent", MultiAgentDistance),
        ("interaction", InteractionAwareDistance),
        ("end_state", EndStateDistance),
    ],
)
def test_distances_by_name(name: str, kind: type) -> None:
    distance = benchmark_distance(name, {})

    assert isinstance(distance, kind)


def test_an_unknown_distance_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown method"):
        benchmark_distance("play2vec", {})


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"method": "play2vec"}, "unknown method"),
        ({"sizes": ()}, "sizes"),
        ({"sizes": (0,)}, "sizes"),
        ({"queries": 0}, ">= 1"),
        ({"k": 0}, ">= 1"),
        ({"queries": 2, "verify": 3}, "verify"),
        ({"threads": 0}, "threads"),
    ],
)
def test_bad_settings_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BenchmarkConfig(**kwargs)


def test_the_thread_count_is_recorded_and_changes_no_result() -> None:
    situations, teams = real_situations(12)
    config = BenchmarkConfig("ball", (12, 30), 3, 3, 2, threads=2)

    result = run_benchmark(situations, teams, config)

    assert result.hardware["threads_per_query"] == 2
    assert all(r.verified_identical for r in result.sizes)
