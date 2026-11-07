#!/usr/bin/env python3
"""Run the bounded, read-only inspectors for datasets present under data/raw."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.inspect_idsse import inspect as inspect_idsse  # noqa: E402
from data.inspect_metrica import inspect as inspect_metrica  # noqa: E402
from data.inspect_pff import inspect as inspect_pff  # noqa: E402
from data.inspect_skillcorner import inspect as inspect_skillcorner  # noqa: E402
from data.inspect_soccertrack import inspect as inspect_soccertrack  # noqa: E402
from data.inspect_soccertrack_v2 import inspect as inspect_soccertrack_v2  # noqa: E402
from data.view import format_message, format_result, format_summary  # noqa: E402


INSPECTORS = {
    "metrica": ("metrica", inspect_metrica),
    "skillcorner": ("skillcorner", inspect_skillcorner),
    "idsse": ("idsse", inspect_idsse),
    "soccertrack": ("soccertrack", inspect_soccertrack),
    "soccertrack_v2": ("soccertrack-v2", inspect_soccertrack_v2),
    "pff": ("pff-world-cup-2022", inspect_pff),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", choices=INSPECTORS, help="inspect only these datasets")
    args = parser.parse_args()

    raw_root = PROJECT_ROOT / "data" / "raw"
    selected = args.datasets or list(INSPECTORS)
    rendered = []
    summary = []
    for name in selected:
        directory, inspector = INSPECTORS[name]
        path = raw_root / directory
        if not path.exists():
            status = f"unavailable ({path} is absent)"
            rendered.append(format_message(name, status))
            summary.append((name, status, ""))
            continue
        try:
            result = inspector(path)
        except (OSError, ValueError, KeyError, StopIteration) as error:
            status = f"inspection failed: {error}"
            rendered.append(format_message(name, status))
            summary.append((name, status, ""))
            continue
        rendered.append(format_result(result))
        summary.append((result.dataset, result.status, result.sampling_rate))

    print("\n\n\n".join(rendered))
    if len(summary) > 1:
        print("\n\n" + format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
