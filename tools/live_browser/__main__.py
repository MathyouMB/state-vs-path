"""``python -m live_browser``: watch matches with live precedent retrieval (P4-c).

uv run python -m live_browser                          # outputs/corpus, port 8768
uv run python -m live_browser --datasets metrica idsse --open
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from dataset_loaders.sources.registry import DATASETS
from evaluation.precedent_search.search import SEARCH_METHODS

from .live import LiveBrowser
from .server import make_server

DEFAULT_CORPUS_DIR = Path("outputs") / "corpus"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m live_browser",
        description=(
            "Replay prepared matches as if live, retrieving the current possession's "
            "precedents under each distance as it unfolds."
        ),
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
        help=f"the prepared corpus (default: {DEFAULT_CORPUS_DIR})",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS),
        help="datasets searched for precedents (default: every prepared one); any match "
        "can be watched",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(SEARCH_METHODS),
        default=list(SEARCH_METHODS),
        help="distances searched (default: all three)",
    )
    parser.add_argument("--threads", type=int, help="threads per search (default: every core)")
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8768, help="port (default: 8768)")
    parser.add_argument("--open", action="store_true", help="open the page in a web browser")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    browser = LiveBrowser(args.corpus, args.datasets, args.methods, args.threads)
    n_matches = len(browser.corpus.matches())
    if n_matches == 0:
        print(f"No prepared matches in {args.corpus}. Run `uv run stratalign prepare` first.")
        return 1

    server = make_server(browser, args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"Serving {n_matches} matches from {args.corpus} at {url} (Ctrl+C to stop)")
    print("Indexing the corpus for search in the background (about 12 s for all of it)")
    browser.start_indexing()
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
