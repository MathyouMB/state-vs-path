"""``python -m benchmark_browser``: serve the benchmark browser on this machine.

uv run python -m benchmark_browser                            # outputs/benchmarks, port 8767
uv run python -m benchmark_browser --results outputs/benchmark   # the first, older benchmarks
uv run python -m benchmark_browser --results path/to/benchmarks --port 9000 --open
"""

from __future__ import annotations

import argparse
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from .benchmarks import Benchmarks
from .server import DEFAULT_HOST, DEFAULT_PORT, make_server

DEFAULT_RESULTS_DIR = Path("outputs") / "benchmarks"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark_browser",
        description="Read the results of `svp benchmark` in a web page.",
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"a folder of benchmarks, or one benchmark's folder (default: {DEFAULT_RESULTS_DIR})",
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
    benchmarks = Benchmarks(args.results)
    count = len(benchmarks.benchmarks())
    if count == 0:
        print(f"No benchmarks in {args.results}. Run `uv run svp benchmark` first.")
        return 1

    server = make_server(benchmarks, args.host, args.port)
    url = f"http://{args.host}:{server.server_address[1]}/"
    noun = "benchmark" if count == 1 else "benchmarks"
    print(f"Serving {count} {noun} from {args.results} at {url} (Ctrl+C to stop)")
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
