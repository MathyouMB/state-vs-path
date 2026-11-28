import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from cli import benchmark as cli_benchmark
from cli.main import build_parser, main
from evaluation.corpus import EvaluationCorpus
from evaluation.protocol import key_of
from nearest_neighbor_retrieval_algorithms.benchmark import BenchmarkConfig
from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import TrackingSequence


def test_defaults_are_the_benchmark_defaults() -> None:
    args = build_parser().parse_args(["benchmark"])
    assert cli_benchmark.to_config(args) == BenchmarkConfig()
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
    assert cli_benchmark.to_config(args) == BenchmarkConfig("ball", (100, 1000), 5, 3, 1, 7)
    threaded = build_parser().parse_args(["benchmark", "--threads", "2"])
    assert cli_benchmark.to_config(threaded).threads == 2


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
        teams={key_of(s): "Home" for s in situations},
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
    assert main(argv) == 0
    assert main(argv) == 0  # a second run never overwrites the first
    folders = sorted(tmp_path.iterdir())
    assert len(folders) == 2
    assert all(f.name.endswith(("_smoke-test", "_smoke-test-2")) for f in folders)
    folder = folders[0]
    assert sorted(p.name for p in folder.iterdir()) == ["benchmark.json", "results.csv", "run.json"]
    record = json.loads((folder / "benchmark.json").read_text())
    assert record["status"] == "complete" and record["error"] is None
    assert record["id"] == folder.name and record["name"] == "Smoke Test"
    assert record["method"] == "ball"
    assert record["config"]["sizes"] == [12, 40]
    assert record["command"].startswith("stratalign benchmark --method ball")
    assert record["finished_at"] and record["duration_seconds"] >= 0
    assert record["hardware"]["threads_per_query"] == 1
    assert [r["size"] for r in record["results"]] == [12, 40]
    assert all(r["verified_identical"] for r in record["results"])
    out = capsys.readouterr().out
    assert "2/2 identical" in out and "one thread" in out


def test_output_dir_writes_into_one_exact_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())
    assert main([*SMALL_RUN, "--output-dir", str(tmp_path / "here")]) == 0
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
