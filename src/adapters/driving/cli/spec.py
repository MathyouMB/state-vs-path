"""``stratalign spec``: a named method's distance as a JSON config, to start an ablation from.

    stratalign spec interaction                        # print it
    stratalign spec interaction > ablation/mine.json   # then edit and run it:
    stratalign evaluate --distance-specs ablation/mine.json --methods interaction

The keys are in ``docs/methods/distance_specs.md``, "Config files".
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from distance_similarity_functions import spec_to_mapping
from evaluation import METHODS

INDENT = "  "


def add_parser(commands: Any) -> None:
    """Register ``spec`` on the ``stratalign`` subcommand parser."""

    parser: argparse.ArgumentParser = commands.add_parser(
        "spec",
        help="print a named method's distance as a JSON config",
        description="Print the distance config of a named method, the form --distance-specs reads.",
    )

    parser.add_argument(
        "name",
        choices=[name for name, method in METHODS.items() if method.spec is not None],
        help="the method",
    )
    parser.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    spec = METHODS[args.name].spec
    assert spec is not None  # the choices are the methods with a spec
    print(config_text(spec_to_mapping(spec)))
    return 0


def config_text(config: dict[str, object]) -> str:
    """`config` as JSON, one key per line and one group per line."""

    lines = [f"{INDENT}{json.dumps(key)}: {json.dumps(value)}" for key, value in config.items()]
    groups = config["groups"]
    assert isinstance(groups, list)  # a config's groups are a list
    group_lines = ",\n".join(f"{INDENT * 2}{json.dumps(group)}" for group in groups)
    lines[-1] = f'{INDENT}"groups": [\n{group_lines}\n{INDENT}]'
    return "{\n" + ",\n".join(lines) + "\n}"
