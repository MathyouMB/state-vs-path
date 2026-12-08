"""The HTTP side: a standard-library server for the page and a small JSON API.

    GET /                                    the page (static/index.html)
    GET /static/<file>                       the page's scripts and styles
    GET /logo.svg                            the project logo (assets/logo.svg)
    GET /api/evaluations                     every evaluation, newest first, with its runs
    GET /api/runs                            [{"id", "label", "datasets", "matches", "situations"}]
    GET /api/runs/<run_id>                   one run's files as JSON (results.Results.run)
    GET /api/runs/<run_id>/calibration.png   the run's reliability diagrams

A run ID may contain ``/`` (``<evaluation>/<run>``); the page sends it URL-encoded as one
path segment (``%2F``), which is decoded after the path is split.

It is meant for one person on their own machine, so it binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override
from urllib.parse import unquote, urlsplit

from run_records import CALIBRATION_FILE

from .results import Results, UnknownRunError

STATIC_DIR = Path(__file__).parent / "static"
# The project logo, served from the repository rather than copied, so there is one logo.
LOGO = Path(__file__).resolve().parents[4] / "assets" / "logo.svg"
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


class ResultsRequestHandler(BaseHTTPRequestHandler):
    results: Results  # set, with do_GET, on the subclass made by make_server
    quiet: bool = False

    @override
    def log_message(self, format: str, *args: Any) -> None:
        if not self.quiet:
            super().log_message(format, *args)

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(value).encode(), "application/json")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def handle_get(self) -> None:
        url = urlsplit(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        try:
            self._route(parts)
        except UnknownRunError as err:
            self._error(HTTPStatus.NOT_FOUND, f"no such run: {err.args[0]}")
        except ValueError as err:  # a results file that cannot be read
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"could not read the run: {err}")

    def _route(self, parts: list[str]) -> None:
        match parts:
            case []:
                self._static("index.html")
            case ["static", name]:
                self._static(name)
            case ["logo.svg"]:
                self._file(LOGO)
            case ["api", "evaluations"]:
                self._json(self.results.evaluation_listing())
            case ["api", "runs"]:
                self._json(self.results.listing())
            case ["api", "runs", run_id]:
                self._json(self.results.run(run_id))
            case ["api", "runs", run_id, name] if name == CALIBRATION_FILE:
                self._file(self.results.calibration(run_id))
            case _:
                self._error(HTTPStatus.NOT_FOUND, "not found")

    def _static(self, name: str) -> None:
        # Only files that are directly in static/ and of a known type; no path components.
        path = STATIC_DIR / name
        if path.parent != STATIC_DIR:
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        self._file(path)

    def _file(self, path: Path) -> None:
        content_type = _CONTENT_TYPES.get(path.suffix)
        if content_type is None or not path.is_file():
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return
        self._send(HTTPStatus.OK, path.read_bytes(), content_type)


def make_server(
    results: Results, host: str = "127.0.0.1", port: int = 8766, *, quiet: bool = False
) -> ThreadingHTTPServer:
    """A server for ``results``, bound but not yet serving (call ``serve_forever``)."""

    # BaseHTTPRequestHandler dispatches a GET to the method named "do_GET"; it is attached
    # here because the project's naming rules (N802) do not allow defining it by that name.
    attributes = {"results": results, "quiet": quiet, "do_GET": ResultsRequestHandler.handle_get}
    handler = type("BoundResultsRequestHandler", (ResultsRequestHandler,), attributes)
    return ThreadingHTTPServer((host, port), handler)
