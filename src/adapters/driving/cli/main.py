"""``stratalign``: the project's command line, one subcommand per entry point.

    stratalign prepare    raw datasets -> prepared corpus (normalised matches on disk)
    stratalign evaluate   prepared corpus -> scores of every retrieval method
    stratalign benchmark  prepared corpus -> exact k-NN speed at 10^4-10^6 situations
    stratalign search     one moment of a match -> its precedents and forecasts (P4-c)
    stratalign figure     one moment of a match -> a pitch figure of it and its precedents
    stratalign spec       a named method -> its distance as a JSON config

Each subcommand has its own module here. A module only defines the subcommand's
arguments, calls library code in the other packages, and prints the result; no pipeline
logic lives in ``cli``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import benchmark, evaluate, feature_ablation, figure, prepare, search, spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratalign",
        description="StratAlign 2.0: multi-agent precedent retrieval over soccer tracking data.",
    )

    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    prepare.add_parser(commands)
    evaluate.add_parser(commands)
    benchmark.add_parser(commands)
    search.add_parser(commands)
    figure.add_parser(commands)
    spec.add_parser(commands)
    feature_ablation.add_parser(commands)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if hasattr(args, "resolve"):  # a subcommand that reads option values from a file
        args = args.resolve(args, argv)

    args.argv = argv  # the command line as typed, for records such as evaluation.json
    status: int = args.run(args)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
