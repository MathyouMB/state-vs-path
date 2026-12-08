"""A folder of evaluations (``outputs/evaluations``): one timestamped folder per run."""

import json
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import urlopen

import pytest

from evaluation_browser.results import Results, UnknownRunError
from evaluation_browser.server import make_server


def metadata(folder: str, started_at: str, **extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "id": folder,
        "name": None,
        "status": "complete",
        "started_at": started_at,
        "duration_seconds": 12.5,
        "datasets": ["metrica", "soccertrack"],
        "config": {"methods": ["ball", "interaction"]},
        "git": {"commit": "abc123", "branch": "master", "dirty": False},
        "error": None,
        **extra,
    }


@pytest.fixture
def evaluations_dir(tmp_path: Path, write_run: Callable[[Path], None]) -> Path:
    """Three evaluations: an older one, a newer named one with a D8 rerun, one running."""

    root = tmp_path / "evaluations"
    old = root / "2026-11-27_09-00-00"
    write_run(old)
    (old / "evaluation.json").write_text(
        json.dumps(metadata(old.name, "2026-11-27T09:00:00-05:00"))
    )
    new = root / "2026-11-28_10-15-02_full"
    write_run(new)
    write_run(new / "without_soccertrack")
    (new / "evaluation.json").write_text(
        json.dumps(metadata(new.name, "2026-11-28T10:15:02-05:00", name="full"))
    )
    running = root / "2026-11-28_11-00-00"
    running.mkdir()
    (running / "evaluation.json").write_text(
        json.dumps(metadata(running.name, "2026-11-28T11:00:00-05:00", status="running"))
    )
    (root / "notes").mkdir()  # not an evaluation
    return root


def test_evaluations_are_newest_first(evaluations_dir: Path) -> None:
    results = Results(evaluations_dir)

    evaluations = results.evaluations()

    assert not results.single
    assert [e.evaluation_id for e in evaluations] == [
        "2026-11-28_11-00-00",
        "2026-11-28_10-15-02_full",
        "2026-11-27_09-00-00",
    ]


def test_run_ids_name_their_evaluation(evaluations_dir: Path) -> None:
    runs = Results(evaluations_dir).runs()

    assert [r.run_id for r in runs] == [
        "2026-11-28_10-15-02_full/all",
        "2026-11-28_10-15-02_full/without_soccertrack",
        "2026-11-27_09-00-00/all",
    ]


def test_evaluation_listing_carries_the_metadata_and_runs(evaluations_dir: Path) -> None:
    listing = Results(evaluations_dir).evaluation_listing()
    running, named, old = listing

    assert (running["status"], running["runs"]) == ("running", [])
    assert named["label"] == "full"  # the --name
    assert old["label"] == "2026-11-27_09-00-00"  # no name: the folder
    assert named["methods"] == ["ball", "interaction"]
    assert (named["commit"], named["dirty"]) == ("abc123", False)
    assert [(r["id"], r["local_id"], r["label"]) for r in named["runs"]] == [
        ("2026-11-28_10-15-02_full/all", "all", "All datasets"),
        (
            "2026-11-28_10-15-02_full/without_soccertrack",
            "without_soccertrack",
            "Without SoccerTrack",
        ),
    ]


def test_a_run_includes_its_evaluation(evaluations_dir: Path) -> None:
    run = Results(evaluations_dir).run("2026-11-28_10-15-02_full/without_soccertrack")

    assert run["local_id"] == "without_soccertrack"
    assert run["evaluation"]["id"] == "2026-11-28_10-15-02_full"
    assert run["evaluation"]["label"] == "full"
    assert run["evaluation"]["record"]["git"]["commit"] == "abc123"


def test_a_folder_without_metadata_is_still_an_evaluation(
    tmp_path: Path, write_run: Callable[[Path], None]
) -> None:
    write_run(tmp_path / "legacy")

    (evaluation,) = Results(tmp_path).evaluations()
    (listed,) = Results(tmp_path).evaluation_listing()

    assert (evaluation.evaluation_id, evaluation.record) == ("legacy", None)
    assert listed["has_record"] is False


def test_a_single_evaluation_folder_keeps_short_run_ids(evaluation_dir: Path) -> None:
    results = Results(evaluation_dir)

    runs = results.runs()
    (evaluation,) = results.evaluation_listing()

    assert results.single
    assert [r.run_id for r in runs] == ["all", "without_soccertrack"]
    assert [r["id"] for r in evaluation["runs"]] == ["all", "without_soccertrack"]


def test_run_ids_cannot_reach_outside_the_listing(evaluations_dir: Path) -> None:
    results = Results(evaluations_dir)

    for run_id in ["notes/all", "2026-11-28_11-00-00/all", "../x/all", "all"]:
        with pytest.raises(UnknownRunError):
            results.run(run_id)


@pytest.fixture
def base_url(evaluations_dir: Path) -> Iterator[str]:
    server = make_server(Results(evaluations_dir), port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


RUN_ID = quote("2026-11-28_10-15-02_full/without_soccertrack", safe="")


def test_serves_the_evaluations(base_url: str) -> None:
    with urlopen(base_url + "/api/evaluations") as response:
        listing = json.loads(response.read())

    assert [e["id"] for e in listing] == [
        "2026-11-28_11-00-00",
        "2026-11-28_10-15-02_full",
        "2026-11-27_09-00-00",
    ]


def test_serves_a_run_by_its_encoded_id(base_url: str) -> None:
    with urlopen(f"{base_url}/api/runs/{RUN_ID}") as response:
        run = json.loads(response.read())

    assert run["label"] == "Without SoccerTrack"


def test_serves_a_runs_calibration_image_by_its_encoded_id(base_url: str) -> None:
    with urlopen(f"{base_url}/api/runs/{RUN_ID}/calibration.png") as response:
        content_type = response.headers["Content-Type"]

    assert content_type == "image/png"
