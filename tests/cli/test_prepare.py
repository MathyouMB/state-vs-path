from pathlib import Path

import numpy as np
import pytest

from cli.main import build_parser, main
from dataset_loaders import prepared
from dataset_loaders.prepared import list_prepared
from dataset_loaders.sources.registry import Dataset
from soccer_situation_domain.match import Match
from soccer_situation_domain.tracking import TrackingSequence


def tiny_match(match_id: str) -> Match:
    seq = TrackingSequence(np.zeros(2), np.zeros((2, 2)), np.zeros((2, 1, 2)), np.zeros((2, 1, 2)))
    return Match(match_id, {1: seq}, {1: np.arange(2, dtype=np.int64)}, ())


def test_defaults_are_every_dataset_and_the_standard_folders() -> None:
    args = build_parser().parse_args(["prepare"])

    assert args.datasets == ["metrica", "idsse", "pff", "soccertrack"]
    assert args.raw_dir == Path("data") / "raw"
    assert args.out == Path("outputs") / "corpus"
    assert not args.overwrite


def test_unknown_dataset_is_rejected_by_the_parser() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["prepare", "--datasets", "skillcorner"])


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_prepare_writes_the_corpus_and_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = Dataset("metrica", "metrica", lambda _: ["G1"], lambda _, m: tiny_match(m))
    monkeypatch.setattr(prepared, "DATASETS", {"metrica": fake})
    out = tmp_path / "corpus"

    status = main(
        ["prepare", "--datasets", "metrica", "--raw-dir", str(tmp_path), "--out", str(out)]
    )

    assert status == 0
    assert [m.match_id for m in list_prepared(out)] == ["G1"]
    assert "1 written, 0 already prepared" in capsys.readouterr().out


def test_prepare_fails_when_no_raw_data_is_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    status = main(["prepare", "--datasets", "metrica", "--raw-dir", str(tmp_path / "none")])

    assert status == 1
    assert "No matches found" in capsys.readouterr().out


def test_synthetic_play_is_prepared_into_its_own_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = Dataset("grf", "grf", lambda _: ["grf-0000"], lambda _, m: tiny_match(m))
    monkeypatch.setattr(prepared, "SYNTHETIC_DATASETS", {"grf": fake})
    monkeypatch.chdir(tmp_path)

    status = main(["prepare", "--synthetic", "--raw-dir", str(tmp_path)])

    assert status == 0
    assert [m.match_id for m in list_prepared(Path("outputs") / "synthetic")] == ["grf-0000"]
    assert list_prepared(Path("outputs") / "corpus") == []


def test_a_corpus_dataset_is_refused_as_synthetic_play(
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = main(["prepare", "--synthetic", "--datasets", "metrica"])

    assert status == 2
    assert "metrica is corpus data; prepare it without --synthetic" in capsys.readouterr().out


def test_synthetic_play_is_refused_in_the_corpus(capsys: pytest.CaptureFixture[str]) -> None:
    status = main(["prepare", "--datasets", "grf"])

    assert status == 2
    assert "grf is synthetic data; prepare it with --synthetic" in capsys.readouterr().out
