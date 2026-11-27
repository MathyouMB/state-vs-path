#!/usr/bin/env python3
"""IDSSE end-to-end demo: top 3 per distance for a query from one match; save a PNG.

Loads a query match and a corpus match with ``dataset_loaders.idsse`` and runs the
shared demo pipeline in ``_compare.py``: segment, extract 5 s situations, orient,
retrieve the top 3 with ball-only, multi-agent and interaction-aware DTW, and save a
figure. It shows the loader working end to end and makes no predictive claim.

Usage:
    uv run python -B scripts/demo_retrievals/compare_idsse.py
    uv run python -B scripts/demo_retrievals/compare_idsse.py --list
    uv run python -B scripts/demo_retrievals/compare_idsse.py --query-match DFL-MAT-J03WMX --corpus-match DFL-MAT-J03WN1
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/

from dataset_loaders.idsse import list_matches, load_match
from demo_retrievals._compare import OUTPUT_DIR, ROOT, Summary, compare_matches
from demo_retrievals._compare import main as _main

DATA_DIR = ROOT / "data" / "raw" / "idsse"
DEFAULT_OUTPUT = OUTPUT_DIR / "compare_idsse.png"
QUERY_MATCH, CORPUS_MATCH = "DFL-MAT-J03WMX", "DFL-MAT-J03WN1"


def run(
    data_dir: Path = DATA_DIR,
    output: Path = DEFAULT_OUTPUT,
    query_match: str = QUERY_MATCH,
    corpus_match: str = CORPUS_MATCH,
    query_id: str | None = None,
) -> Summary:
    return compare_matches(
        "IDSSE", load_match, data_dir, output, query_match, corpus_match, query_id
    )


def main(argv: list[str] | None = None) -> int:
    return _main(
        argv,
        (__doc__ or "").splitlines()[0],
        run,
        list_matches,
        DATA_DIR,
        DEFAULT_OUTPUT,
        QUERY_MATCH,
        CORPUS_MATCH,
    )


if __name__ == "__main__":
    raise SystemExit(main())
