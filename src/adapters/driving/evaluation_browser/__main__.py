"""``python -m evaluation_browser``: serve the evaluation browser on this machine.

uv run python -m evaluation_browser                          # outputs/evaluations, port 8766
uv run python -m evaluation_browser --results outputs/evaluation   # one older evaluation
uv run python -m evaluation_browser --results path/to/evaluations --port 9000 --open
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from .results import Results
from .server import DEFAULT_HOST, DEFAULT_PORT, make_server

DEFAULT_RESULTS_DIR = Path("outputs") / "evaluations"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation_browser",
        description="Read the results of `svp evaluate` in a web page.",
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=(
            f"a folder of evaluations, or one evaluation's folder (default: {DEFAULT_RESULTS_DIR})"
        ),
    )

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
    results = Results(args.results)
    n_evaluations = len(results.evaluations())
    n_runs = len(results.runs())
    if n_evaluations == 0:
        print(f"No evaluations in {args.results}. Run `uv run svp evaluate` first.")
        return 1

    server = make_server(results, args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"

    runs = "run" if n_runs == 1 else "runs"
    evaluations = "evaluation" if n_evaluations == 1 else "evaluations"
    print(
        f"Serving {n_evaluations} {evaluations} ({n_runs} {runs}) from {args.results} "
        f"at {url} (Ctrl+C to stop)"
    )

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
