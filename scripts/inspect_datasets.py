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
from data.inspection import format_result  # noqa: E402


INSPECTORS = {
    "metrica": ("metrica", inspect_metrica),
    "skillcorner": ("skillcorner", inspect_skillcorner),
    "idsse": ("idsse", inspect_idsse),
    "soccertrack": ("soccertrack", inspect_soccertrack),
    "soccertrack_v2": ("soccertrack-v2", inspect_soccertrack_v2),
    "pff": ("pff-world-cup-2022", inspect_pff),
}


def _comparison_summary(raw_root: Path) -> str:
    """Return a concise, live inventory after the full inspector run."""

    counts = {
        "Metrica": len(list((raw_root / "metrica" / "data").glob("Sample_Game_*"))),
        "SkillCorner": len(list((raw_root / "skillcorner" / "data" / "matches").glob("*/"))),
        "IDSSE": len(list((raw_root / "idsse").glob("*positions*.xml"))),
        "SoccerTrack-v2": len(list((raw_root / "soccertrack-v2" / "gsr").glob("*/"))),
        "PFF tracking": len(
            list((raw_root / "pff-world-cup-2022" / "Tracking Data").glob("*.jsonl.bz2"))
        ),
        "PFF metadata": len(list((raw_root / "pff-world-cup-2022" / "Metadata").glob("*.json"))),
    }
    return "\n".join(
        [
            "Cross-provider comparison summary:",
            (
                f"  Local matches: Metrica {counts['Metrica']}, SkillCorner {counts['SkillCorner']}, "
                f"IDSSE {counts['IDSSE']}, SoccerTrack-v2 {counts['SoccerTrack-v2']}, "
                f"PFF tracking {counts['PFF tracking']}/64 (metadata {counts['PFF metadata']}/64)."
            ),
            "  Native rates differ: 10 Hz, 25 Hz, and 29.97 Hz; no resampling was performed.",
            "  Every provider supplies player and ball x/y, but units, axes, identity, and missingness differ.",
            "  Provider velocity is absent from Metrica, SkillCorner, and SoccerTrack-v2.",
            "  Detailed evidence and unresolved questions: docs/dataset_comparison.md",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", choices=INSPECTORS, help="inspect only these datasets")
    args = parser.parse_args()

    raw_root = PROJECT_ROOT / "data" / "raw"
    selected = args.datasets or list(INSPECTORS)
    rendered = []
    for name in selected:
        directory, inspector = INSPECTORS[name]
        path = raw_root / directory
        if not path.exists():
            rendered.append(f"Dataset: {name}\nStatus: unavailable ({path} is absent)")
            continue
        try:
            rendered.append(format_result(inspector(path)))
        except (OSError, ValueError, KeyError, StopIteration) as error:
            rendered.append(f"Dataset: {name}\nStatus: inspection failed: {error}")

    if not args.datasets:
        rendered.append(_comparison_summary(raw_root))

    print("\n\n".join(rendered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
