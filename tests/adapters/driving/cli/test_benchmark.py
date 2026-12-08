import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cli import benchmark as cli_benchmark
from cli.main import build_parser, main
from evaluation import BenchmarkConfig
from prepared_corpus import PreparedCorpus
from situation_corpus import EvaluationCorpus
from soccer_situation_domain import Situation, TrackingSequence, situation_key


def test_defaults_are_the_benchmark_defaults() -> None:
    args = build_parser().parse_args(["benchmark"])
    config = cli_benchmark.to_config(args)

    assert config == BenchmarkConfig()
    assert args.datasets == ["metrica", "idsse", "pff", "soccertrack"]
    assert args.runs_dir == Path("outputs") / "benchmarks"
    assert args.output_dir is None and args.name is None


def test_options_reach_the_config() -> None:
    args = build_parser().parse_args(
        [
            "benchmark",
            "--method",
            "ball",
            "--sizes",
            "100",
            "1000",
            "--queries",
            "5",
            "--k",
            "3",
            "--verify",
            "1",
            "--seed",
            "7",
        ]
    )

    config = cli_benchmark.to_config(args)

    assert config == BenchmarkConfig("ball", (100, 1000), 5, 3, 1, 7)


@pytest.mark.parametrize("index", ["flat", "clustered", "signatures"])
def test_every_index_kind_reaches_the_config(index: str) -> None:
    args = build_parser().parse_args(["benchmark", "--index", index])

    config = cli_benchmark.to_config(args)

    assert config.index == index


def test_threads_reach_the_config() -> None:
    args = build_parser().parse_args(["benchmark", "--threads", "2"])

    config = cli_benchmark.to_config(args)

    assert config.threads == 2


def test_prefix_seconds_reach_the_config_as_frames() -> None:
    args = build_parser().parse_args(["benchmark", "--prefix-seconds", "5", "1", "2", "2"])

    config = cli_benchmark.to_config(args)

    assert config.prefix_frames == (25, 50, 125)


def test_growing_reaches_the_config() -> None:
    args = build_parser().parse_args(["benchmark", "--prefix-seconds", "1", "5", "--growing"])

    config = cli_benchmark.to_config(args)

    assert config.growing and config.prefix_frames == (25, 125)
    assert not cli_benchmark.to_config(build_parser().parse_args(["benchmark"])).growing


def test_a_growing_benchmark_keeps_every_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())
    lengths = ["--prefix-seconds", "0.2", "0.4", "--growing"]

    exit_code = main([*SMALL_RUN, *lengths, "--output-dir", str(tmp_path)])
    out = capsys.readouterr().out
    record = json.loads((tmp_path / "benchmark.json").read_text())

    assert exit_code == 0
    assert (tmp_path / "updates.csv").exists()
    assert record["config"]["growing"] is True
    assert "Growing" in out and "2/2 identical" in out


def synthetic_corpus() -> EvaluationCorpus:
    rng = np.random.default_rng(0)
    situations = []
    for i in range(12):
        n = 10
        ball = np.cumsum(rng.normal(size=(n, 2)), axis=0)
        seq = TrackingSequence(
            np.arange(n, dtype=np.float64) * 0.04, ball, np.zeros((n, 1, 2)), np.zeros((n, 1, 2))
        )
        situations.append(Situation(id=f"s{i}", match_id=f"m{i % 3}", period=1, tracking=seq))
    return EvaluationCorpus(
        situations=tuple(situations),
        outcomes={},
        teams={situation_key(s): "Home" for s in situations},
        datasets={"m0": "metrica", "m1": "metrica", "m2": "idsse"},
        excluded_by_match={m: Counter() for m in ("m0", "m1", "m2")},
    )


SMALL_RUN = [
    "benchmark",
    "--method",
    "ball",
    "--sizes",
    "12",
    "40",
    "--queries",
    "3",
    "--k",
    "2",
    "--verify",
    "2",
]


def test_each_benchmark_gets_a_timestamped_folder_with_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())
    argv = [*SMALL_RUN, "--runs-dir", str(tmp_path), "--name", "Smoke Test"]

    first_exit = main(argv)
    second_exit = main(argv)  # a second run never overwrites the first
    out = capsys.readouterr().out
    folders = sorted(tmp_path.iterdir())
    folder = folders[0]
    record = json.loads((folder / "benchmark.json").read_text())

    assert (first_exit, second_exit) == (0, 0)
    assert len(folders) == 2
    assert all(f.name.endswith(("_smoke-test", "_smoke-test-2")) for f in folders)
    assert sorted(p.name for p in folder.iterdir()) == ["benchmark.json", "results.csv", "run.json"]
    assert record["status"] == "complete" and record["error"] is None
    assert record["id"] == folder.name and record["name"] == "Smoke Test"
    assert record["method"] == "ball"
    assert record["config"]["sizes"] == [12, 40]
    assert record["command"].startswith("stratalign benchmark --method ball")
    assert record["finished_at"] and record["duration_seconds"] >= 0
    assert record["hardware"]["threads_per_query"] == 1
    assert [r["size"] for r in record["results"]] == [12, 40]
    assert all(r["verified_identical"] for r in record["results"])
    assert "2/2 identical" in out and "one thread" in out


def test_the_thread_count_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())

    exit_code = main([*SMALL_RUN, "--threads", "2", "--output-dir", str(tmp_path)])
    record = json.loads((tmp_path / "benchmark.json").read_text())
    results = json.loads((tmp_path / "run.json").read_text())

    assert exit_code == 0
    assert record["hardware"]["threads_per_query"] == 2
    assert results["hardware"]["threads_per_query"] == 2


def test_output_dir_writes_into_one_exact_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())

    exit_code = main([*SMALL_RUN, "--output-dir", str(tmp_path / "here")])

    assert exit_code == 0
    assert (tmp_path / "here" / "results.csv").exists()
    assert (tmp_path / "here" / "benchmark.json").exists()


def test_a_failed_benchmark_is_recorded_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(cli_benchmark, "run_benchmark", broken)

    with pytest.raises(RuntimeError):
        main([*SMALL_RUN, "--output-dir", str(tmp_path)])

    record = json.loads((tmp_path / "benchmark.json").read_text())
    assert record["status"] == "failed"
    assert record["error"] == "RuntimeError: out of memory"


def test_invalid_settings_fail_before_loading_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> EvaluationCorpus:
        raise AssertionError("loaded the corpus")

    monkeypatch.setattr(cli_benchmark, "load_corpus", fail)

    with pytest.raises(ValueError, match="verify"):
        main(["benchmark", "--queries", "1", "--verify", "2"])

    with pytest.raises(ValueError, match="at most 5 s"):
        main(["benchmark", "--prefix-seconds", "1", "6"])

    with pytest.raises(ValueError, match="prefix lengths to report"):
        main(["benchmark", "--growing"])


def synthetic_pool() -> EvaluationCorpus:
    """The synthetic corpus's situations moved to matches of their own, as GRF games are."""

    situations = tuple(
        replace(s, match_id=f"grf-{s.match_id}") for s in synthetic_corpus().situations
    )
    return EvaluationCorpus(
        situations=situations,
        outcomes={},
        teams={situation_key(s): "Away" for s in situations},
        datasets={s.match_id: "grf" for s in situations},
        excluded_by_match={},
    )


def test_queries_from_a_folder_are_drawn_from_its_matches_at_each_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    drawn: list[tuple[PreparedCorpus, int, int]] = []

    def pool(store: PreparedCorpus, matches: int, seed: int) -> EvaluationCorpus:
        drawn.append((store, matches, seed))
        return synthetic_pool()

    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())
    monkeypatch.setattr(cli_benchmark, "load_query_pool", pool)
    lengths = ["--prefix-seconds", "0.2", "0.4", "--queries-from", "outputs/synthetic"]

    exit_code = main([*SMALL_RUN, *lengths, "--output-dir", str(tmp_path)])
    record = json.loads((tmp_path / "benchmark.json").read_text())
    out = capsys.readouterr().out

    assert exit_code == 0
    assert drawn == [(PreparedCorpus(Path("outputs/synthetic")), 3, 0)]
    assert record["queries_from"] == "outputs/synthetic"
    assert [(r["size"], r["frames"]) for r in record["results"]] == [
        (12, 5),
        (12, 10),
        (40, 5),
        (40, 10),
    ]
    assert all(r["verified_identical"] for r in record["results"])
    assert "never indexed" in out and "verifying grf-" in out
