import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cli import evaluate as cli_evaluate
from cli.main import build_parser, main
from distance_similarity_functions import (
    NAMED_SPECS,
    spec_to_mapping,
)
from evaluation import EvaluationConfig
from situation_corpus import EvaluationCorpus
from soccer_situation_domain import (
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)


def parse(argv: list[str]) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    return cli_evaluate.resolve(args, argv)


def test_defaults_match_the_protocol_and_cover_everything() -> None:
    args = parse(["evaluate"])
    config = cli_evaluate.to_config(args)

    assert config == EvaluationConfig(workers=args.workers)
    assert args.datasets == ["metrica", "idsse", "pff"]
    assert args.corpus == Path("outputs") / "corpus"
    assert args.runs_dir == Path("outputs") / "evaluations"  # a new timestamped folder each time
    assert (args.output_dir, args.name) == (None, None)


def test_options_reach_the_config() -> None:
    args = parse(
        [
            "evaluate",
            "--methods",
            "ball",
            "play2vec",
            "--targets",
            "final_third",
            "--k",
            "10",
            "--k-grid",
            "5",
            "10",
            "--seed",
            "3",
            "--workers",
            "2",
            "--retriever",
            "cascade",
            "--last-seconds",
            "ball=0.2",
        ]
    )

    config = cli_evaluate.to_config(args)

    assert config.retriever == "cascade"
    assert config.last_seconds == {"ball": 0.2}
    assert config.methods == ("ball", "play2vec")
    assert config.targets == ("final_third",)
    assert (config.k, config.k_grid, config.seed, config.workers) == (10, (5, 10), 3, 2)


def test_the_situation_length_reaches_the_corpus_and_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lengths = []

    def load(_corpus: Path, _datasets: list[str], situation_seconds: float) -> EvaluationCorpus:
        lengths.append(situation_seconds)
        return synthetic_corpus()

    monkeypatch.setattr(cli_evaluate, "load_corpus", load)

    main(["evaluate", *QUICK, "--situation-seconds", "3", "--output-dir", str(tmp_path)])
    evaluation = json.loads((tmp_path / "evaluation.json").read_text())
    run = json.loads((tmp_path / "run.json").read_text())

    assert lengths == [3.0]
    assert evaluation["config"]["situation_seconds"] == 3.0
    assert run["config"]["situation_seconds"] == 3.0


def test_a_config_file_sets_defaults_and_the_command_line_wins(tmp_path: Path) -> None:
    path = tmp_path / "run.toml"
    path.write_text('datasets = ["metrica"]\nmethods = ["ball"]\nk = 10\noutput-dir = "out/x"\n')

    args = parse(["evaluate", "--config", str(path), "--k", "5"])

    assert args.datasets == ["metrica"]
    assert args.methods == ["ball"]
    assert args.k == 5  # the command line overrides the file
    assert args.output_dir == Path("out/x")


def test_a_config_file_can_set_the_last_seconds(tmp_path: Path) -> None:
    path = tmp_path / "run.toml"
    path.write_text('last-seconds = ["ball=0.2", "end_state=1"]\n')

    config = cli_evaluate.to_config(parse(["evaluate", "--config", str(path)]))

    assert config.last_seconds == {"ball": 0.2, "end_state": 1.0}


def test_the_band_and_the_matches_reach_the_config() -> None:
    args = parse(
        ["evaluate", "--band-seconds", "ball=0", "multi_agent=0", "--matches", "development"]
    )

    config = cli_evaluate.to_config(args)

    assert config.band_seconds == {"ball": 0.0, "multi_agent": 0.0}
    assert config.matches == "development"


def test_by_default_every_match_and_every_band_is_kept() -> None:
    config = cli_evaluate.to_config(parse(["evaluate"]))

    assert (config.matches, config.band_seconds) == ("all", {})


def test_band_seconds_must_name_a_method_and_a_length() -> None:
    args = parse(["evaluate", "--band-seconds", "ball"])

    with pytest.raises(ValueError, match="--band-seconds: expected METHOD=SECONDS"):
        cli_evaluate.to_config(args)


@pytest.mark.parametrize("setting", ["ball", "ball=", "0.2", "ball=short"])
def test_last_seconds_must_name_a_method_and_a_length(setting: str) -> None:
    args = parse(["evaluate", "--last-seconds", setting])

    with pytest.raises(ValueError, match="expected METHOD=SECONDS"):
        cli_evaluate.to_config(args)


def test_a_config_file_with_an_unknown_option_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "run.toml"
    path.write_text("neighbours = 3\n")

    with pytest.raises(SystemExit, match="unknown options"):
        parse(["evaluate", "--config", str(path)])


def test_unknown_methods_are_rejected_by_the_parser() -> None:
    with pytest.raises(SystemExit):
        parse(["evaluate", "--methods", "dtw"])


def synthetic_corpus() -> EvaluationCorpus:
    rng = np.random.default_rng(0)
    situations = []
    for match in ("A", "B", "C"):
        for i in range(8):
            ball = np.cumsum(rng.normal(size=(6, 2)), axis=0)
            seq = TrackingSequence(np.zeros(6), ball, np.zeros((6, 1, 2)), np.zeros((6, 1, 2)))
            situations.append(Situation(f"{match}{i}", match, 1, seq))
    outcomes = {
        situation_key(s): SituationOutcome(
            list(NextAction)[i % 4], list(PossessionEnd)[i % 4], bool(i % 2)
        )
        for i, s in enumerate(situations)
    }
    return EvaluationCorpus(
        tuple(situations),
        outcomes,
        {situation_key(s): "Home" for s in situations},
        {"A": "metrica", "B": "soccertrack", "C": "idsse"},
        {m: Counter() for m in "ABC"},
    )


def test_evaluate_runs_with_and_without_soccertrack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli_evaluate, "load_corpus", lambda *_: synthetic_corpus())

    status = main(
        [
            *[
                "evaluate",
                "--methods",
                "ball",
                "--classifiers",
                "--k",
                "3",
                "--k-grid",
                "3",
                "--max-neighbours",
                "6",
                "--workers",
                "1",
            ],
            *["--datasets", "metrica", "idsse", "pff", "soccertrack"],
            "--output-dir",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    record = json.loads((tmp_path / "evaluation.json").read_text())

    assert status == 0
    assert (tmp_path / "scores.csv").is_file()
    assert (tmp_path / "without_soccertrack" / "scores.csv").is_file()
    assert "24 situations from 3 matches" in out
    assert "without soccertrack: 16 situations from 2 matches" in out
    assert record["status"] == "complete"
    assert [r["id"] for r in record["runs"]] == ["all", "without_soccertrack"]


QUICK = [
    "--methods",
    "ball",
    "--classifiers",
    "--k",
    "3",
    "--k-grid",
    "3",
    "--max-neighbours",
    "6",
    "--workers",
    "1",
]


def test_each_evaluation_gets_a_new_timestamped_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_evaluate, "load_corpus", lambda *_: synthetic_corpus())
    runs = tmp_path / "evaluations"

    with_soccertrack = ["--datasets", "metrica", "idsse", "pff", "soccertrack"]
    first_exit = main(
        ["evaluate", *QUICK, *with_soccertrack, "--runs-dir", str(runs), "--name", "First try"]
    )
    second_exit = main(["evaluate", *QUICK, "--runs-dir", str(runs)])
    folders = sorted(p.name for p in runs.iterdir())
    named = next(runs / f for f in folders if f.endswith("_first-try"))
    record = json.loads((named / "evaluation.json").read_text())

    assert (first_exit, second_exit) == (0, 0)
    assert len(folders) == 2
    assert all(re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d.*", name) for name in folders)
    assert (record["name"], record["status"], record["id"]) == ("First try", "complete", named.name)
    assert record["command"].startswith("stratalign evaluate --methods ball")
    assert record["datasets"] == ["metrica", "idsse", "pff", "soccertrack"]
    assert record["duration_seconds"] >= 0
    assert (named / "scores.csv").is_file()
    assert (named / "without_soccertrack" / "run.json").is_file()


def test_every_run_has_its_calibration_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_evaluate, "load_corpus", lambda *_: synthetic_corpus())

    exit_code = main(["evaluate", *QUICK, "--output-dir", str(tmp_path)])

    assert exit_code == 0
    assert (tmp_path / "calibration.png").is_file()
    assert (tmp_path / "without_soccertrack" / "calibration.png").is_file()


def test_a_failed_evaluation_is_recorded_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_evaluate, "load_corpus", lambda *_: synthetic_corpus())

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("ranking broke")

    monkeypatch.setattr(cli_evaluate, "evaluate", broken)

    with pytest.raises(RuntimeError, match="ranking broke"):
        main(["evaluate", *QUICK, "--output-dir", str(tmp_path)])

    record = json.loads((tmp_path / "evaluation.json").read_text())
    assert record["status"] == "failed"
    assert record["error"] == "RuntimeError: ranking broke"
    assert record["finished_at"] is not None


def test_invalid_settings_fail_before_loading_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> EvaluationCorpus:
        raise AssertionError("the corpus should not be loaded")

    monkeypatch.setattr(cli_evaluate, "load_corpus", fail)

    with pytest.raises(ValueError, match="must exceed"):
        main(["evaluate", "--k", "80"])


def write_spec(folder: Path, mapping: dict[str, object]) -> Path:
    path = folder / f"{mapping['name']}.json"
    path.write_text(json.dumps(mapping))
    return path


def ball_config(name: str) -> dict[str, object]:
    return spec_to_mapping(replace(NAMED_SPECS["ball"], name=name))


def test_distance_specs_are_the_methods_unless_others_are_named(tmp_path: Path) -> None:
    mine = write_spec(tmp_path, ball_config("mine"))

    alone = cli_evaluate.to_config(parse(["evaluate", "--distance-specs", str(mine)]))
    with_ball = cli_evaluate.to_config(
        parse(["evaluate", "--distance-specs", str(mine), "--methods", "ball"])
    )

    assert alone.methods == ("mine",)
    assert with_ball.methods == ("ball", "mine")
    assert alone.distance_specs == (ball_config("mine"),)


def test_a_bad_distance_spec_file_is_named(tmp_path: Path) -> None:
    config = ball_config("bad") | {"frame_cost": "cosine"}
    bad = write_spec(tmp_path, config)

    with pytest.raises(ValueError, match=r"bad\.json: frame_cost must be one of"):
        cli_evaluate.to_config(parse(["evaluate", "--distance-specs", str(bad)]))


def test_a_run_records_the_distance_specs_it_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_evaluate, "load_corpus", lambda *_: synthetic_corpus())
    mapping = ball_config("mine")
    mine = write_spec(tmp_path, mapping)

    main(["evaluate", *QUICK, "--distance-specs", str(mine), "--output-dir", str(tmp_path / "run")])

    record = json.loads((tmp_path / "run" / "evaluation.json").read_text())
    scores = (tmp_path / "run" / "scores.csv").read_text()
    assert record["config"]["methods"] == ["ball", "mine"]
    assert record["config"]["distance_specs"] == [mapping]
    assert ",mine," in scores
