import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from evaluation import EvaluationConfig, EvaluationResult
from run_records import (
    BENCHMARK_FILE,
    COMPLETE,
    FAILED,
    METADATA_FILE,
    finish_record,
    git_state,
    new_evaluation_dir,
    read_record,
    run_summary,
    start_record,
    write_record,
)
from run_records.folders import RUNNING, slug, versions
from situation_corpus import EvaluationCorpus

NOW = datetime(2026, 11, 28, 10, 15, 2)


def test_folders_are_named_by_time_and_never_reused(tmp_path: Path) -> None:
    first = new_evaluation_dir(tmp_path / "evaluations", now=NOW)
    second = new_evaluation_dir(tmp_path / "evaluations", now=NOW)
    named = new_evaluation_dir(tmp_path / "evaluations", "Full run, all data!", now=NOW)

    assert [first.name, second.name, named.name] == [
        "2026-11-28_10-15-02",
        "2026-11-28_10-15-02-2",
        "2026-11-28_10-15-02_full-run-all-data",
    ]
    assert first.is_dir() and not any(first.iterdir())


def test_a_name_becomes_a_slug() -> None:
    name = slug("Without PFF")

    assert name == "without-pff"


def test_a_name_needs_letters_or_digits() -> None:
    with pytest.raises(ValueError, match="no letters or digits"):
        slug("  --  ")


def running_record(tmp_path: Path) -> dict[str, Any]:
    return start_record(
        tmp_path / "2026-11-28_10-15-02",
        name=None,
        command="stratalign evaluate --methods ball",
        corpus_dir=Path("outputs/corpus"),
        datasets=["metrica"],
        config=EvaluationConfig(methods=("ball",)),
        git={"commit": "abc", "branch": "master", "dirty": False},
        started_at=NOW,
    )


def test_the_record_starts_running(tmp_path: Path) -> None:
    record = running_record(tmp_path)

    assert record["id"] == "2026-11-28_10-15-02"
    assert record["status"] == RUNNING
    assert record["finished_at"] is None
    assert record["config"]["methods"] == ["ball"]
    assert record["versions"]["python"]


def test_a_completed_record_has_its_duration(tmp_path: Path) -> None:
    record = running_record(tmp_path)

    done = finish_record(record, COMPLETE, now=NOW + timedelta(seconds=90))

    assert (done["status"], done["duration_seconds"], done["error"]) == (COMPLETE, 90.0, None)


def test_a_failed_record_has_its_error(tmp_path: Path) -> None:
    record = running_record(tmp_path)

    failed = finish_record(record, FAILED, "ValueError: bad", now=NOW + timedelta(seconds=1))

    assert (failed["status"], failed["error"]) == (FAILED, "ValueError: bad")


def test_a_record_finishes_only_with_a_final_status(tmp_path: Path) -> None:
    record = running_record(tmp_path)

    with pytest.raises(ValueError, match="final status"):
        finish_record(record, RUNNING)


def test_write_and_read_a_record(tmp_path: Path) -> None:
    before = read_record(tmp_path)

    path = write_record(tmp_path, {"id": "x", "status": RUNNING})
    write_record(tmp_path, {"id": "x", "status": COMPLETE})  # replaced, not appended
    after = read_record(tmp_path)

    assert before is None
    assert path == tmp_path / METADATA_FILE
    assert after == {"id": "x", "status": COMPLETE}
    assert json.loads(path.read_text())["status"] == COMPLETE
    assert sorted(p.name for p in tmp_path.iterdir()) == [METADATA_FILE]  # no temp file left


def test_a_record_can_have_another_file_name(tmp_path: Path) -> None:
    path = write_record(tmp_path, {"id": "b"}, BENCHMARK_FILE)
    evaluation = read_record(tmp_path)
    benchmark = read_record(tmp_path, BENCHMARK_FILE)

    assert path == tmp_path / BENCHMARK_FILE
    assert evaluation is None  # no evaluation.json
    assert benchmark == {"id": "b"}


def test_run_summary_names_the_run_and_its_folder() -> None:
    corpus = EvaluationCorpus((), {}, {}, {}, {"A": Counter()})
    result = EvaluationResult(EvaluationConfig(), corpus, {}, {"ball": 1.24, "interaction": 2.0})

    everything = run_summary("", result)
    subset = run_summary("without_soccertrack", result)

    assert everything == {
        "id": "all",
        "folder": ".",
        "matches": 0,
        "situations": 0,
        "ranking_seconds": 3.2,
    }
    assert subset["folder"] == "without_soccertrack"


def test_git_state_outside_a_repository_is_none(tmp_path: Path) -> None:
    state = git_state(tmp_path)

    assert state is None


def test_git_state_inside_this_repository() -> None:
    state = git_state(Path(__file__).parent)

    assert state is not None
    assert len(state["commit"]) == 40
    assert isinstance(state["dirty"], bool)


def test_versions_include_the_packages_that_change_results() -> None:
    found = versions()

    assert set(found) >= {"python", "numpy", "numba", "stratalign2"}
    assert found["numpy"]
