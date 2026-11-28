"""``stratalign``: the project's command line, one subcommand per entry point.

    stratalign prepare    raw datasets -> prepared corpus (normalised matches on disk)

Each subcommand has its own module here. A module only defines the subcommand's
arguments, calls library code in the other packages, and prints the result; no pipeline
logic lives in ``cli``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from . import prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratalign",
        description="StratAlign 2.0: multi-agent precedent retrieval over soccer tracking data.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    prepare.add_parser(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    status: int = args.run(args)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
