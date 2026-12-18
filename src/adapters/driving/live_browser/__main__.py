"""``python -m live_browser``: watch matches with live precedent retrieval (P4-c).

uv run python -m live_browser                          # outputs/corpus, port 8768
uv run python -m live_browser --datasets metrica idsse --open

Synthetic play prepared with ``svp prepare --synthetic`` (``outputs/synthetic``) is
listed too: it can be watched and searched from, but is never a precedent.
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from precedent_search import SEARCH_METHODS
from prepared_corpus import list_prepared
from situation_corpus import CORPUS_DATASETS

from .live import LiveBrowser
from .server import DEFAULT_HOST, DEFAULT_PORT, make_server

DEFAULT_CORPUS_DIR = Path("outputs") / "corpus"
DEFAULT_SYNTHETIC_DIR = Path("outputs") / "synthetic"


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
        "--synthetic",
        type=Path,
        default=DEFAULT_SYNTHETIC_DIR,
        help="prepared synthetic play to watch, never searched as precedents "
        f"(default: {DEFAULT_SYNTHETIC_DIR}, if it exists)",
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(CORPUS_DATASETS),
        help="datasets searched for precedents (default: every prepared one); any match "
        "can be watched",
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(SEARCH_METHODS),
        default=list(SEARCH_METHODS),
        help="distances searched (default: all four)",
    )

    parser.add_argument("--threads", type=int, help="threads per search (default: every core)")
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"address to bind (default: {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})"
    )
    parser.add_argument("--open", action="store_true", help="open the page in a web browser")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    browser = LiveBrowser(
        args.corpus, args.datasets, args.methods, args.threads, synthetic_dir=args.synthetic
    )
    n_corpus = len(list_prepared(args.corpus))
    if n_corpus == 0:
        print(f"No prepared matches in {args.corpus}. Run `uv run svp prepare` first.")
        return 1

    n_synthetic = len(browser.corpus.synthetic_matches())

    server = make_server(browser, args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"Serving {n_corpus} matches from {args.corpus} at {url} (Ctrl+C to stop)")
    if n_synthetic:
        print(f"Also {n_synthetic} synthetic games from {args.synthetic}, never precedents")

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
