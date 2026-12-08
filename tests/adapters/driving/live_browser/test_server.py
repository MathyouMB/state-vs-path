import json
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from live_browser.__main__ import build_parser, main
from live_browser.live import LiveBrowser
from live_browser.playback import CHUNK_DTYPE
from live_browser.server import make_server


def serve(browser: LiveBrowser) -> Iterator[str]:
    server = make_server(browser, port=0, quiet=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def base_url(ready_browser: LiveBrowser) -> Iterator[str]:
    yield from serve(ready_browser)


@pytest.fixture
def indexing_url(corpus_dir: Path) -> Iterator[str]:
    yield from serve(LiveBrowser(corpus_dir, ["metrica"], threads=1))


def get(url: str) -> tuple[int, str, bytes]:
    try:
        with urlopen(url) as response:
            return response.status, response.headers["Content-Type"], response.read()
    except HTTPError as err:
        return err.code, err.headers["Content-Type"], err.read()


def test_serves_the_page(base_url: str) -> None:
    status, content_type, body = get(base_url + "/")

    assert (status, content_type.split(";")[0]) == (200, "text/html")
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
    assert body == (Path(__file__).parents[4] / "assets" / "logo.svg").read_bytes()


@pytest.mark.parametrize("path", ["/static/..%2F__init__.py", "/static/missing.js", "/nope"])
def test_unknown_or_outside_paths_are_not_found(base_url: str, path: str) -> None:
    status, _, _ = get(base_url + path)

    assert status == 404


def test_lists_the_matches(base_url: str) -> None:
    status, _, body = get(base_url + "/api/matches")

    assert status == 200 and len(json.loads(body)) == 3


def test_serves_a_match_overview(base_url: str) -> None:
    status, _, body = get(base_url + "/api/matches/metrica/Sample_Game_1")

    assert status == 200 and json.loads(body)["possessions"]


def test_serves_tracking_as_float32(base_url: str, ready_browser: LiveBrowser) -> None:
    url = base_url + "/api/matches/metrica/Sample_Game_1/tracking?period=1&start=0&count=10"
    tracking = ready_browser.corpus.load("metrica", "Sample_Game_1").tracking[1]
    slots = 1 + tracking.home_players.shape[1] + tracking.away_players.shape[1]

    status, content_type, body = get(url)
    data = np.frombuffer(body, dtype=CHUNK_DTYPE).reshape(10, slots, 2)

    assert (status, content_type) == (200, "application/octet-stream")
    assert np.array_equal(data[:, 0], tracking.ball[:10, :2].astype(np.float32))


def test_reports_that_it_is_ready(base_url: str) -> None:
    status, _, body = get(base_url + "/api/status")

    assert status == 200 and json.loads(body)["ready"]


def test_lists_a_matchs_situations(base_url: str) -> None:
    status, _, body = get(base_url + "/api/matches/metrica/Sample_Game_1/situations")

    assert status == 200 and any(s["in_corpus"] for s in json.loads(body))


def test_answers_a_live_search(base_url: str) -> None:
    url = base_url + "/api/matches/metrica/Sample_Game_1/live?period=1&row=800&k=4"

    status, _, body = get(url)
    answer = json.loads(body)

    assert status == 200 and answer["query"]["searchable"]
    assert len(answer["results"][0]["precedents"]) == 4


def test_serves_a_precedent_situation(base_url: str) -> None:
    _, _, body = get(base_url + "/api/matches/metrica/Sample_Game_1/live?period=1&row=800&k=4")
    precedent = json.loads(body)["results"][0]["precedents"][0]

    status, _, body = get(f"{base_url}/api/situations/{precedent['match_id']}/{precedent['id']}")

    assert status == 200 and len(json.loads(body)["frames"]) == 125


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/api/matches/metrica/Sample_Game_1/live?period=1", 400),
        ("/api/matches/metrica/Sample_Game_1/live?period=1&row=5&k=0", 400),
        ("/api/matches/metrica/Sample_Game_1/live?period=7&row=5", 404),
        ("/api/matches/pff/Sample_Game_1/live?period=1&row=5", 404),
        ("/api/situations/Sample_Game_1/nope", 404),
        ("/api/matches/metrica/Sample_Game_1/tracking?period=1&start=0", 400),
        ("/api/matches/metrica/Sample_Game_1/tracking?period=x&start=0&count=1", 400),
        ("/api/matches/metrica/Sample_Game_1/tracking?period=9&start=0&count=1", 404),
        ("/api/matches/pff/Sample_Game_1", 404),
    ],
)
def test_bad_requests_are_errors(base_url: str, path: str, status: int) -> None:
    code, content_type, body = get(base_url + path)

    assert (code, content_type) == (status, "application/json")
    assert "error" in json.loads(body)


def test_search_is_unavailable_while_indexing(indexing_url: str) -> None:
    status, _, status_body = get(indexing_url + "/api/status")
    code, _, live_body = get(
        indexing_url + "/api/matches/metrica/Sample_Game_1/live?period=1&row=800"
    )
    playback, _, _ = get(indexing_url + "/api/matches/metrica/Sample_Game_1")

    assert status == 200 and not json.loads(status_body)["ready"]
    assert code == 503 and "indexing" in json.loads(live_body)["error"]
    assert playback == 200  # playback works


def test_main_defaults() -> None:
    args = build_parser().parse_args([])

    assert (args.corpus, args.host, args.port) == (Path("outputs") / "corpus", "127.0.0.1", 8768)
    assert (
        args.methods == ["ball", "multi_agent", "interaction", "end_state"] and args.threads is None
    )


def test_main_reports_an_empty_corpus(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--corpus", str(tmp_path)])

    assert exit_code == 1
    assert "stratalign prepare" in capsys.readouterr().out
