"""``python -m evaluation_browser``: serve the evaluation browser on this machine.

uv run python -m evaluation_browser                          # outputs/evaluation, port 8766
uv run python -m evaluation_browser --results path/to/evaluation --port 9000 --open
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from .results import Results
from .server import make_server

DEFAULT_RESULTS_DIR = Path("outputs") / "evaluation"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation_browser",
        description="Read the results of `stratalign evaluate` in a web page.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"the folder `stratalign evaluate` wrote (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="port (default: 8766)")
    parser.add_argument("--open", action="store_true", help="open the page in a web browser")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = Results(args.results)
    n_runs = len(results.runs())
    if n_runs == 0:
        print(f"No evaluation runs in {args.results}. Run `uv run stratalign evaluate` first.")
        return 1

    server = make_server(results, args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    runs = "run" if n_runs == 1 else "runs"
    print(f"Serving {n_runs} {runs} from {args.results} at {url} (Ctrl+C to stop)")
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
