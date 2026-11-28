import json
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import pytest
from benchmark_browser.__main__ import build_parser, main
from benchmark_browser.benchmarks import Benchmarks
from benchmark_browser.server import make_server


@pytest.fixture
def base_url(benchmarks_dir: Path) -> Iterator[str]:
    server = make_server(Benchmarks(benchmarks_dir), port=0, quiet=True)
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
    assert status == 200 and content_type.startswith("text/html")
    assert b"/static/app.js" in body and b"Benchmark browser" in body
    for name, kind in [("app.js", "text/javascript"), ("style.css", "text/css")]:
        status, content_type, _ = get(f"{base_url}/static/{name}")
        assert (status, content_type.split(";")[0]) == (200, kind)


def test_serves_the_project_logo(base_url: str) -> None:
    status, content_type, body = get(base_url + "/logo.svg")
    assert (status, content_type) == (200, "image/svg+xml")
    assert body == (Path(__file__).parents[2] / "assets" / "logo.svg").read_bytes()


def test_lists_benchmarks_and_serves_one(base_url: str) -> None:
    status, content_type, body = get(base_url + "/api/benchmarks")
    assert (status, content_type) == (200, "application/json")
    assert [b["label"] for b in json.loads(body)][:2] == ["2026-11-28_11-00-00", "m4"]
    status, _, body = get(base_url + "/api/benchmarks/" + quote("2026-11-28_10-00-00_m4"))
    bench = json.loads(body)
    assert status == 200 and len(bench["results"]) == 2 and bench["record"]["name"] == "m4"


@pytest.mark.parametrize(
    "path",
    ["/static/..%2F__init__.py", "/static/missing.js", "/nope", "/api/benchmarks/notes"],
)
def test_unknown_or_outside_paths_are_not_found(base_url: str, path: str) -> None:
    assert get(base_url + path)[0] == 404


def test_an_unknown_benchmark_says_so(base_url: str) -> None:
    status, content_type, body = get(base_url + "/api/benchmarks/nope")
    assert (status, content_type) == (404, "application/json")
    assert "no such benchmark" in json.loads(body)["error"]


def test_an_unreadable_benchmark_is_a_server_error(benchmarks_dir: Path, base_url: str) -> None:
    (benchmarks_dir / "2026-11-28_09-00-00" / "run.json").write_text("{not json")
    status, _, body = get(base_url + "/api/benchmarks/2026-11-28_09-00-00")
    assert status == 500
    assert "could not read" in json.loads(body)["error"]


def test_main_defaults_and_an_empty_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = build_parser().parse_args([])
    assert (args.results, args.host, args.port) == (
        Path("outputs") / "benchmarks",
        "127.0.0.1",
        8767,
    )
    assert main(["--results", str(tmp_path)]) == 1
    assert "stratalign benchmark" in capsys.readouterr().out
