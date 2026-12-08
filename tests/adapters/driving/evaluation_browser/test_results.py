from collections.abc import Callable
from pathlib import Path

import pytest

from evaluation_browser.results import (
    Results,
    UnknownRunError,
    corpus_summary,
    read_csv,
    run_label,
)
from run_records import ALL_RUN_ID


def test_finds_the_top_run_then_the_subfolder_runs(evaluation_dir: Path) -> None:
    runs = Results(evaluation_dir).runs()

    assert [(r.run_id, r.path) for r in runs] == [
        (ALL_RUN_ID, evaluation_dir),
        ("without_soccertrack", evaluation_dir / "without_soccertrack"),
    ]


def test_a_missing_or_empty_folder_has_no_runs(tmp_path: Path) -> None:
    missing = Results(tmp_path / "missing").runs()
    empty = Results(tmp_path).runs()

    assert missing == []
    assert empty == []


def test_a_subfolder_named_like_the_top_run_is_skipped(
    tmp_path: Path, write_run: Callable[[Path], None]
) -> None:
    write_run(tmp_path)
    write_run(tmp_path / ALL_RUN_ID)

    runs = Results(tmp_path).runs()

    assert [r.path for r in runs] == [tmp_path]


def test_a_folder_without_its_own_results_is_a_folder_of_evaluations(
    tmp_path: Path, write_run: Callable[[Path], None]
) -> None:
    # No scores.csv or evaluation.json at the top: each result folder inside is an
    # evaluation of its own, and its run IDs say which.
    write_run(tmp_path / "without_pff")

    results = Results(tmp_path)
    runs = results.runs()

    assert not results.single
    assert [r.run_id for r in runs] == ["without_pff/all"]


@pytest.mark.parametrize(
    ("run_id", "label"),
    [
        ("all", "All datasets"),
        ("without_soccertrack", "Without SoccerTrack"),
        ("without_idsse", "Without IDSSE"),
        ("without_new_data", "Without new data"),
        ("k_sweep", "K sweep"),
    ],
)
def test_run_labels(run_id: str, label: str) -> None:
    found = run_label(run_id)

    assert found == label


def test_read_csv_parses_numbers_and_keeps_names_as_text(evaluation_dir: Path) -> None:
    rows = read_csv(evaluation_dir / "scores.csv")

    assert rows[0] == {
        "target": "final_third",
        "method": "base_rate",
        "k": None,
        "n": 120,
        "brier": 0.5,
        "log_loss": 0.69,
    }
    assert rows[5]["log_loss"] is None  # NaN, which JSON cannot carry


def test_read_csv_rejects_a_malformed_number(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("target,method,k,brier\nfinal_third,ball,5,oops\n")

    with pytest.raises(ValueError, match="oops"):
        read_csv(path)


def test_listing_summarises_each_run_corpus(evaluation_dir: Path) -> None:
    (evaluation,) = Results(evaluation_dir).evaluation_listing()

    assert evaluation["runs"] == [
        {
            "id": "all",
            "local_id": "all",
            "label": "All datasets",
            "datasets": ["metrica", "soccertrack"],
            "matches": 3,
            "situations": 120,
        },
        {
            "id": "without_soccertrack",
            "local_id": "without_soccertrack",
            "label": "Without SoccerTrack",
            "datasets": ["metrica"],
            "matches": 2,
            "situations": 120,
        },
    ]


def test_corpus_summary_of_a_missing_record() -> None:
    summary = corpus_summary(None)

    assert summary == {"datasets": [], "matches": 0, "situations": None}


def test_run_returns_every_file(evaluation_dir: Path) -> None:
    run = Results(evaluation_dir).run("all")

    assert run["id"] == "all"
    assert run["label"] == "All datasets"
    assert run["path"] == str(evaluation_dir)
    assert run["summary"]["matches"] == 3
    assert len(run["scores"]) == 6
    assert run["comparisons"][1] == {
        "target": "final_third",
        "metric": "brier",
        "method": "interaction",
        "baseline": "ball",
        "mean_diff": 0.01,
        "ci_low": -0.002,
        "ci_high": 0.02,
    }
    assert run["record"]["ranking_seconds"] == {"ball": 1.5, "interaction": 4.0}
    assert run["calibration"] is True


def test_a_run_with_only_scores(tmp_path: Path) -> None:
    (tmp_path / "scores.csv").write_text("target,method,k,n,brier,log_loss\n")

    run = Results(tmp_path).run("all")

    assert (run["scores"], run["comparisons"], run["record"], run["calibration"]) == (
        [],
        [],
        None,
        False,
    )


@pytest.mark.parametrize("run_id", ["notes", "missing", "../evaluation", "."])
def test_unknown_runs(evaluation_dir: Path, run_id: str) -> None:
    results = Results(evaluation_dir)

    with pytest.raises(UnknownRunError):
        results.run(run_id)


def test_the_calibration_image_of_an_unknown_run(evaluation_dir: Path) -> None:
    results = Results(evaluation_dir)

    with pytest.raises(UnknownRunError):
        results.calibration("notes")


def test_the_calibration_image_of_a_run(evaluation_dir: Path) -> None:
    path = Results(evaluation_dir).calibration("all")

    assert path == evaluation_dir / "calibration.png"
