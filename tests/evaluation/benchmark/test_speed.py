import csv
import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from dataset_loaders.prepared import PreparedMatch
from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.end_state import MIN_FRAMES, EndStateDistance
from distance_similarity_functions.interaction import InteractionAwareDistance
from distance_similarity_functions.multi_agent import MultiAgentDistance
from evaluation.benchmark import speed
from evaluation.benchmark.speed import (
    BenchmarkConfig,
    benchmark_distance,
    format_results,
    hardware_info,
    load_query_pool,
    prefix_query,
    run_benchmark,
    write_benchmark,
)
from evaluation.corpus import EvaluationCorpus
from soccer_situation_domain.situation import Situation, situation_key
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


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction", "end_state"])
def test_prefix_lengths_give_a_row_per_size_and_length_each_exact(method: str) -> None:
    situations, teams = real_situations()
    config = BenchmarkConfig(
        method=method, sizes=(30, 200), queries=6, k=5, verify=2, prefix_frames=(MIN_FRAMES, 15, N)
    )
    columns = {"ball": 2, "multi_agent": 13, "interaction": 17, "end_state": 37}[method]

    result = run_benchmark(situations, teams, config)

    assert [(r.size, r.frames) for r in result.sizes] == [
        (30, MIN_FRAMES),
        (30, 15),
        (30, N),
        (200, MIN_FRAMES),
        (200, 15),
        (200, N),
    ]
    for r in result.sizes:
        assert r.verified == 2 and r.verified_identical
        assert r.index_bytes == r.size * N * columns * 8  # end_state: a state after every frame


@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
def test_growing_queries_give_a_row_per_length_and_keep_every_update(method: str) -> None:
    situations, teams = real_situations()
    lengths = (5, 12, N)
    config = BenchmarkConfig(
        method=method,
        sizes=(30, 200),
        queries=4,
        k=5,
        verify=2,
        prefix_frames=lengths,
        growing=True,
    )
    messages: list[str] = []

    result = run_benchmark(situations, teams, config, on_progress=messages.append)

    assert [(r.size, r.frames) for r in result.sizes] == [
        (s, f) for s in (30, 200) for f in lengths
    ]
    assert all(r.verified == 2 and r.verified_identical for r in result.sizes)
    assert [(u.size, u.query, u.frames) for u in result.updates] == [
        (size, query, frames)
        for size in (30, 200)
        for query in range(4)
        for frames in range(5, N + 1)
    ]
    first, later = result.updates[0], result.updates[1]
    assert first.started == first.tables and first.scored == first.started
    assert later.scored == later.tables  # every table grown, and any new ones started
    assert any("a frame at a time" in m for m in messages)


def test_growing_updates_are_written_one_per_row(tmp_path: Path) -> None:
    situations, teams = real_situations(10)
    config = BenchmarkConfig("ball", (10,), 2, 3, 1, prefix_frames=(15, N), growing=True)
    result = run_benchmark(situations, teams, config)

    written = write_benchmark(result, tmp_path / "out")
    with written[1].open() as handle:
        updates = list(csv.DictReader(handle))

    assert [p.name for p in written] == ["results.csv", "updates.csv", "run.json"]
    assert [int(u["frames"]) for u in updates] == list(range(15, N + 1)) * 2
    assert json.loads(written[2].read_text())["config"]["growing"] is True


def test_without_prefix_lengths_each_row_is_the_whole_query() -> None:
    situations, teams = real_situations(12)

    result = run_benchmark(situations, teams, BenchmarkConfig("ball", (12, 30), 3, 3, 1))

    assert [(r.size, r.frames) for r in result.sizes] == [(12, N), (30, N)]


def query_pool(count: int) -> EvaluationCorpus:
    """Situations of matches the real ones never share, as a pool of synthetic queries."""

    situations = [replace(s, match_id=f"grf-{s.match_id}") for s in real_situations(count)[0]]
    return EvaluationCorpus(
        situations=tuple(situations),
        outcomes={},
        teams={situation_key(s): "Away" for s in situations},
        datasets={s.match_id: "grf" for s in situations},
        excluded_by_match={},
    )


def test_queries_from_a_pool_are_searched_but_never_indexed() -> None:
    situations, teams = real_situations(20)
    config = BenchmarkConfig("multi_agent", (20, 60), 4, 3, 2, prefix_frames=(10, N))
    messages: list[str] = []

    result = run_benchmark(situations, teams, config, messages.append, query_pool(8))

    verified = [m for m in messages if "verifying" in m]
    assert verified and all("grf-" in m for m in verified)
    for r in result.sizes:
        assert r.verified_identical
        assert r.bounded_median == r.size  # nothing excluded: no pool match is in the index


def test_a_prefix_query_is_the_situation_s_first_frames() -> None:
    situation = real_situations(1)[0][0]

    first = prefix_query(situation, 5)
    whole = prefix_query(situation, N)

    assert (first.id, first.match_id) == (f"{situation.id}-first5", situation.match_id)
    np.testing.assert_array_equal(first.tracking.ball, situation.tracking.ball[:5])
    np.testing.assert_array_equal(first.tracking.away_players, situation.tracking.away_players[:5])
    assert whole is situation


def test_a_prefix_longer_than_the_queries_is_rejected() -> None:
    situations, teams = real_situations(12)
    config = BenchmarkConfig("ball", (12,), 3, 3, 1, prefix_frames=(N + 1,))

    with pytest.raises(ValueError, match="at most the queries"):
        run_benchmark(situations, teams, config)


def test_a_query_pool_is_a_seeded_draw_of_the_prepared_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = [PreparedMatch("grf", f"grf-{i:04d}", Path(f"grf-{i:04d}")) for i in range(10)]
    drawn: list[list[str]] = []

    def corpus_of(matches: Iterable[tuple[str, str]]) -> EvaluationCorpus:
        drawn.append([match_id for _, match_id in matches])
        return query_pool(1)

    monkeypatch.setattr(speed, "list_prepared", lambda _: prepared)
    monkeypatch.setattr(PreparedMatch, "load", lambda match: match.match_id)
    monkeypatch.setattr(speed, "build_corpus", corpus_of)

    load_query_pool(Path("outputs/synthetic"), 4, seed=0)
    load_query_pool(Path("outputs/synthetic"), 4, seed=0)
    load_query_pool(Path("outputs/synthetic"), 50, seed=0)

    first, again, everything = drawn
    assert len(set(first)) == 4 and first == sorted(first) and set(first) <= set(everything)
    assert again == first
    assert everything == [match.match_id for match in prepared]


def test_a_folder_without_prepared_matches_is_no_query_pool(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no prepared matches"):
        load_query_pool(tmp_path, 4, seed=0)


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
        ({"prefix_frames": (0, 5)}, "at least one frame"),
        ({"prefix_frames": (10, 5)}, "distinct and increasing"),
        ({"prefix_frames": (5, 5)}, "distinct and increasing"),
        ({"method": "end_state", "index": "clustered", "prefix_frames": (10,)}, "never clustered"),
        ({"method": "end_state", "index": "signatures", "prefix_frames": (10,)}, "never clustered"),
        ({"index": "boxes"}, "unknown index"),
        ({"growing": True}, "prefix lengths to report"),
        ({"growing": True, "method": "end_state", "prefix_frames": (10,)}, "nothing to grow"),
        ({"growing": True, "index": "clustered", "prefix_frames": (10,)}, "flat index"),
        ({"growing": True, "index": "signatures", "prefix_frames": (10,)}, "flat index"),
    ],
)
def test_bad_settings_are_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BenchmarkConfig(**kwargs)


@pytest.mark.parametrize("index", ["clustered", "signatures"])
@pytest.mark.parametrize("method", ["ball", "multi_agent", "interaction"])
def test_every_index_finds_exactly_what_an_exhaustive_search_finds_at_each_length(
    index: str, method: str
) -> None:
    situations, teams = real_situations()
    config = BenchmarkConfig(
        method=method, sizes=(200,), queries=4, k=5, verify=4, index=index, prefix_frames=(6, N)
    )

    result = run_benchmark(situations, teams, config)

    assert [r.frames for r in result.sizes] == [6, N]
    assert all(r.verified == 4 and r.verified_identical for r in result.sizes)


def test_the_thread_count_is_recorded_and_changes_no_result() -> None:
    situations, teams = real_situations(12)
    config = BenchmarkConfig("ball", (12, 30), 3, 3, 2, threads=2)

    result = run_benchmark(situations, teams, config)

    assert result.hardware["threads_per_query"] == 2
    assert all(r.verified_identical for r in result.sizes)
