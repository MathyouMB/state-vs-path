"""The folder a subcommand writes its run into, and the command line it records there."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path

from evaluation.folders import new_evaluation_dir


def output_folder(args: argparse.Namespace) -> Path:
    """``--output-dir`` if given (created), else a new timestamped folder under ``--runs-dir``."""

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        return Path(args.output_dir)
    return new_evaluation_dir(args.runs_dir, args.name)


def command_line(args: argparse.Namespace, subcommand: str) -> str:
    """The ``stratalign`` command as typed, or just the subcommand when it was not recorded."""

    return shlex.join(["stratalign", *getattr(args, "argv", [subcommand])])
