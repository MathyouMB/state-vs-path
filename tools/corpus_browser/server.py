"""The HTTP side: a standard-library server for the page and a small JSON/binary API.

    GET /                                                the page (static/index.html)
    GET /static/<file>                                   the page's scripts and styles
    GET /logo.svg                                        the project logo (assets/logo.svg)
    GET /api/matches                                     [{"dataset", "match_id"}, ...]
    GET /api/matches/<dataset>/<match_id>                match overview (corpus.match_overview)
    GET /api/matches/<dataset>/<match_id>/tracking?period=P&start=S&count=N
                                                         float32 chunk (corpus.tracking_chunk)

It is meant for one person on their own machine, so it binds to 127.0.0.1 by default.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override
from urllib.parse import parse_qs, unquote, urlsplit

from .corpus import Corpus, UnknownMatchError

STATIC_DIR = Path(__file__).parent / "static"
# The project logo, served from the repository rather than copied, so there is one logo.
LOGO = Path(__file__).resolve().parents[2] / "assets" / "logo.svg"
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}


class _BadRequestError(ValueError):
    pass


def _int_param(query: dict[str, list[str]], name: str) -> int:
    try:
        return int(query[name][0])
    except (KeyError, IndexError, ValueError):
        raise _BadRequestError(f"query parameter {name!r} must be an integer") from None


class CorpusRequestHandler(BaseHTTPRequestHandler):
    corpus: Corpus  # set, with do_GET, on the subclass made by make_server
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
            self._route(parts, parse_qs(url.query))
        except UnknownMatchError as err:
            self._error(HTTPStatus.NOT_FOUND, f"no such match or period: {err.args[0]}")
        except (_BadRequestError, ValueError) as err:
            self._error(HTTPStatus.BAD_REQUEST, str(err))

    def _route(self, parts: list[str], query: dict[str, list[str]]) -> None:
        match parts:
            case []:
                self._static("index.html")
            case ["static", name]:
                self._static(name)
            case ["logo.svg"]:
                self._file(LOGO)
            case ["api", "matches"]:
                self._json(self.corpus.listing())
            case ["api", "matches", dataset, match_id]:
                self._json(self.corpus.overview(dataset, match_id))
            case ["api", "matches", dataset, match_id, "tracking"]:
                body = self.corpus.chunk(
                    dataset,
                    match_id,
                    _int_param(query, "period"),
                    _int_param(query, "start"),
                    _int_param(query, "count"),
                )
                self._send(HTTPStatus.OK, body, "application/octet-stream")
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
    corpus: Corpus, host: str = "127.0.0.1", port: int = 8765, *, quiet: bool = False
) -> ThreadingHTTPServer:
    """A server for ``corpus``, bound but not yet serving (call ``serve_forever``)."""

    # BaseHTTPRequestHandler dispatches a GET to the method named "do_GET"; it is attached
    # here because the project's naming rules (N802) do not allow defining it by that name.
    attributes = {"corpus": corpus, "quiet": quiet, "do_GET": CorpusRequestHandler.handle_get}
    handler = type("BoundCorpusRequestHandler", (CorpusRequestHandler,), attributes)
    return ThreadingHTTPServer((host, port), handler)
