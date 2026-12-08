"""Files that find the repository by counting folders count correctly.

The raw-data tests look for their data from there and skip if it is missing, so a wrong count, for
example after a file moves, would skip them everywhere without an error.
"""

from __future__ import annotations

import re
from pathlib import Path

REPOSITORY = Path(__file__).parents[1]
COUNTED_PARENT = re.compile(r"Path\(__file__\)(?:\.resolve\(\))?\.parents\[(\d+)\]")


def test_every_counted_parent_is_the_repository() -> None:
    files = [file for top in ("src", "tests", "tools") for file in (REPOSITORY / top).rglob("*.py")]

    counted = {
        str(file.relative_to(REPOSITORY)): file.parents[int(count)]
        for file in files
        for count in COUNTED_PARENT.findall(file.read_text(encoding="utf-8"))
    }

    assert counted
    assert {file: parent for file, parent in counted.items() if parent != REPOSITORY} == {}
