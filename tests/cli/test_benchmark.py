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
    assert args.output_dir == Path("outputs") / "benchmark"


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


def test_benchmark_runs_and_saves_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_benchmark, "load_corpus", lambda *_: synthetic_corpus())
    argv = [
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
    status = main([*argv, "--output-dir", str(tmp_path)])
    assert status == 0
    assert (tmp_path / "ball" / "results.csv").exists()
    assert (tmp_path / "ball" / "run.json").exists()
    out = capsys.readouterr().out
    assert "2/2 identical" in out and "one core" in out


def test_invalid_settings_fail_before_loading_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> EvaluationCorpus:
        raise AssertionError("loaded the corpus")

    monkeypatch.setattr(cli_benchmark, "load_corpus", fail)
    with pytest.raises(ValueError, match="verify"):
        main(["benchmark", "--queries", "1", "--verify", "2"])
