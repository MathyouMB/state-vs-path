import json
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest
from corpus_browser.__main__ import build_parser, main
from corpus_browser.corpus import CHUNK_DTYPE, Corpus
from corpus_browser.server import make_server

from dataset_loaders.prepared import write_match
from soccer_situation_domain.match import Match


@pytest.fixture
def base_url(tmp_path: Path, sample_match: Match) -> Iterator[str]:
    write_match(replace(sample_match, match_id="Sample_Game_1"), "metrica", tmp_path)
    server = make_server(Corpus(tmp_path), port=0, quiet=True)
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


def test_serves_the_page(base_url: str) -> None:
    status, content_type, body = get(base_url + "/")

    assert status == 200
    assert content_type.startswith("text/html")
    assert b"/static/app.js" in body


@pytest.mark.parametrize(
    ("name", "kind"), [("app.js", "text/javascript"), ("style.css", "text/css")]
)
def test_serves_the_page_assets(base_url: str, name: str, kind: str) -> None:
    status, content_type, _ = get(f"{base_url}/static/{name}")

    assert (status, content_type.split(";")[0]) == (200, kind)


def test_serves_the_project_logo(base_url: str) -> None:
    status, content_type, body = get(base_url + "/logo.svg")

    assert (status, content_type) == (200, "image/svg+xml")
    assert body == (Path(__file__).parents[2] / "assets" / "logo.svg").read_bytes()


@pytest.mark.parametrize("path", ["/static/..%2F__init__.py", "/static/missing.js", "/nope"])
def test_unknown_or_outside_paths_are_not_found(base_url: str, path: str) -> None:
    status, _, _ = get(base_url + path)

    assert status == 404


def test_lists_matches(base_url: str) -> None:
    status, _, body = get(base_url + "/api/matches")

    assert status == 200
    assert json.loads(body) == [{"dataset": "metrica", "match_id": "Sample_Game_1"}]


def test_serves_a_match_overview(base_url: str) -> None:
    status, _, body = get(base_url + "/api/matches/metrica/Sample_Game_1")
    overview = json.loads(body)

    assert status == 200
    assert overview["periods"][0]["n_frames"] == 10
    assert len(overview["events"]) == 5


def test_serves_tracking_as_float32(base_url: str) -> None:
    url = base_url + "/api/matches/metrica/Sample_Game_1/tracking?period=1&start=0&count=10"

    status, content_type, body = get(url)
    data = np.frombuffer(body, dtype=CHUNK_DTYPE).reshape(10, 6, 2)

    assert (status, content_type) == (200, "application/octet-stream")
    assert data[2, 0, 0] == 2.0  # the ball's x at row 2


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ("period=1&start=0", 400),
        ("period=x&start=0&count=1", 400),
        ("period=9&start=0&count=1", 404),
    ],
)
def test_bad_tracking_requests_are_errors(base_url: str, query: str, status: int) -> None:
    code, content_type, body = get(f"{base_url}/api/matches/metrica/Sample_Game_1/tracking?{query}")

    assert code == status
    assert content_type == "application/json"
    assert "error" in json.loads(body)


def test_an_unknown_match_is_not_found(base_url: str) -> None:
    status, _, _ = get(base_url + "/api/matches/pff/Sample_Game_1")

    assert status == 404


def test_main_defaults() -> None:
    args = build_parser().parse_args([])

    assert (args.corpus, args.host, args.port) == (Path("outputs") / "corpus", "127.0.0.1", 8765)


def test_main_reports_an_empty_corpus(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--corpus", str(tmp_path)])

    assert exit_code == 1
    assert "stratalign prepare" in capsys.readouterr().out
