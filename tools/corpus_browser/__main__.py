"""``python -m corpus_browser``: serve the corpus browser on this machine.

uv run python -m corpus_browser                        # outputs/corpus, port 8765
uv run python -m corpus_browser --corpus path/to/corpus --port 9000 --open
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from .corpus import Corpus
from .server import make_server

DEFAULT_CORPUS_DIR = Path("outputs") / "corpus"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m corpus_browser",
        description="Browse the prepared corpus and play its matches back in a web page.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="open the page in a web browser")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    corpus = Corpus(args.corpus)
    n_matches = len(corpus.matches())
    if n_matches == 0:
        print(f"No prepared matches in {args.corpus}. Run `uv run stratalign prepare` first.")
        return 1

    server = make_server(corpus, args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"Serving {n_matches} matches from {args.corpus} at {url} (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
