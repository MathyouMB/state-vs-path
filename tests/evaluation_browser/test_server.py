import json
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from evaluation_browser.__main__ import build_parser, main
from evaluation_browser.results import Results
from evaluation_browser.server import make_server


@pytest.fixture
def base_url(evaluation_dir: Path) -> Iterator[str]:
    server = make_server(Results(evaluation_dir), port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url: str) -> tuple[int, str, bytes]:
    try:
        with urlopen(url) as response:
            return response.status, response.headers["Content-Type"], response.read()
    except HTTPError as err:
        return err.code, err.headers["Content-Type"], err.read()


def test_serves_the_page_and_its_assets(base_url: str) -> None:
    status, content_type, body = get(base_url + "/")
    assert status == 200
    assert content_type.startswith("text/html")
    assert b"/static/app.js" in body
    for name, kind in [("app.js", "text/javascript"), ("style.css", "text/css")]:
        status, content_type, _ = get(f"{base_url}/static/{name}")
        assert (status, content_type.split(";")[0]) == (200, kind)


def test_serves_the_project_logo(base_url: str) -> None:
    status, content_type, body = get(base_url + "/logo.svg")
    assert (status, content_type) == (200, "image/svg+xml")
    assert body == (Path(__file__).parents[2] / "assets" / "logo.svg").read_bytes()


@pytest.mark.parametrize(
    "path",
    [
        "/static/..%2F__init__.py",
        "/static/missing.js",
        "/nope",
        "/api/runs/all/scores.csv",
        "/api/runs/all/..%2Frun.json",
    ],
)
def test_unknown_or_outside_paths_are_not_found(base_url: str, path: str) -> None:
    assert get(base_url + path)[0] == 404


def test_lists_runs_and_serves_one(base_url: str) -> None:
    status, _, body = get(base_url + "/api/runs")
    assert status == 200
    assert [r["id"] for r in json.loads(body)] == ["all", "without_soccertrack"]

    status, content_type, body = get(base_url + "/api/runs/without_soccertrack")
    assert (status, content_type) == (200, "application/json")
    run = json.loads(body)  # strict JSON: the NaN in scores.csv arrives as null
    assert run["label"] == "Without SoccerTrack"
    assert run["scores"][5]["log_loss"] is None
    assert len(run["comparisons"]) == 2


def test_serves_the_calibration_image(evaluation_dir: Path, base_url: str) -> None:
    png = (evaluation_dir / "calibration.png").read_bytes()
    assert get(base_url + "/api/runs/all/calibration.png") == (200, "image/png", png)


def test_an_unknown_run_is_not_found(base_url: str) -> None:
    for path in ["/api/runs/notes", "/api/runs/notes/calibration.png"]:
        status, content_type, body = get(base_url + path)
        assert (status, content_type) == (404, "application/json")
        assert "no such run" in json.loads(body)["error"]


def test_an_unreadable_run_is_a_server_error(evaluation_dir: Path, base_url: str) -> None:
    (evaluation_dir / "scores.csv").write_text("target,method,k,brier\nfinal_third,ball,5,oops\n")
    status, _, body = get(base_url + "/api/runs/all")
    assert status == 500
    assert "oops" in json.loads(body)["error"]


def test_main_defaults_and_an_empty_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = build_parser().parse_args([])
    assert (args.results, args.host, args.port) == (
        Path("outputs") / "evaluations",
        "127.0.0.1",
        8766,
    )
    assert main(["--results", str(tmp_path)]) == 1
    assert "stratalign evaluate" in capsys.readouterr().out
