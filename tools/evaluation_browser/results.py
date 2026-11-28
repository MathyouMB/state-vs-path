"""What the browser serves: the evaluation runs on disk, and each run's files as plain data.

``stratalign evaluate`` writes one run into a folder (``scores.csv``, ``comparisons.csv``,
``calibration.png``, ``run.json``) and, under D8, a rerun without SoccerTrack into a
subfolder of it. A **run** here is any folder, the top one or one directly inside it,
that holds a ``scores.csv``. The top folder's run is called ``all``; the others are called
by their folder name.

Everything here is plain data (dicts, lists, paths), so the HTTP layer in ``server.py``
only routes and encodes.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_RUN_ID = "all"
SCORES = "scores.csv"
COMPARISONS = "comparisons.csv"
CALIBRATION = "calibration.png"
RUN_RECORD = "run.json"

# CSV columns kept as text; every other column is read as a number (empty means None).
TEXT_COLUMNS = frozenset({"target", "method", "metric", "baseline"})

DATASET_NAMES = {
    "metrica": "Metrica",
    "idsse": "IDSSE",
    "pff": "PFF",
    "soccertrack": "SoccerTrack",
}


class UnknownRunError(KeyError):
    """No evaluation run with that ID."""


@dataclass(frozen=True)
class Run:
    """One evaluation run: its ID and the folder its files are in."""

    run_id: str
    path: Path

    @property
    def label(self) -> str:
        return run_label(self.run_id)


def run_label(run_id: str) -> str:
    """A name for the sidebar: ``all`` -> "All datasets", ``without_pff`` -> "Without PFF"."""

    if run_id == ROOT_RUN_ID:
        return "All datasets"
    if run_id.startswith("without_"):
        dataset = run_id.removeprefix("without_")
        return f"Without {DATASET_NAMES.get(dataset, dataset.replace('_', ' '))}"
    return run_id.replace("_", " ").capitalize()


def _cell(column: str, value: str) -> str | int | float | None:
    if column in TEXT_COLUMNS:
        return value
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    number = float(value)  # a malformed number is an error, not text
    return number if math.isfinite(number) else None  # JSON has no NaN


def read_csv(path: Path) -> list[dict[str, str | int | float | None]]:
    """The rows of a results CSV, with numbers parsed (see ``TEXT_COLUMNS``)."""

    with path.open(newline="") as f:
        return [{c: _cell(c, v) for c, v in row.items()} for row in csv.DictReader(f)]


def corpus_summary(record: dict[str, Any] | None) -> dict[str, Any]:
    """The datasets, match count and situation count from a ``run.json`` record."""

    corpus = (record or {}).get("corpus", {})
    matches = corpus.get("matches", {})
    return {
        "datasets": list(matches),
        "matches": sum(len(ids) for ids in matches.values()),
        "situations": corpus.get("situations"),
    }


class Results:
    """The evaluation folder written by ``stratalign evaluate`` (``outputs/evaluation``).

    Nothing is cached: the files are small, and a rerun shows up on the next request.
    """

    def __init__(self, evaluation_dir: Path) -> None:
        self.evaluation_dir = Path(evaluation_dir)

    def runs(self) -> list[Run]:
        """The top folder's run first (if it has one), then the subfolders' runs by name."""

        if not self.evaluation_dir.is_dir():
            return []
        top = (
            [Run(ROOT_RUN_ID, self.evaluation_dir)]
            if (self.evaluation_dir / SCORES).is_file()
            else []
        )
        # a subfolder named like the top run would be ambiguous, so it is skipped
        subs = [
            Run(sub.name, sub)
            for sub in sorted(self.evaluation_dir.iterdir())
            if sub.name != ROOT_RUN_ID and sub.is_dir() and (sub / SCORES).is_file()
        ]
        return top + subs

    def _find(self, run_id: str) -> Run:
        # Look the run up in the listing rather than joining the name into a path, so a
        # request can only ever reach a folder that runs() found.
        for run in self.runs():
            if run.run_id == run_id:
                return run
        raise UnknownRunError(run_id)

    def listing(self) -> list[dict[str, Any]]:
        """Every run, with enough of its corpus to describe it in the sidebar."""

        return [
            {"id": run.run_id, "label": run.label, **corpus_summary(_record(run.path))}
            for run in self.runs()
        ]

    def run(self, run_id: str) -> dict[str, Any]:
        """One run's scores, comparisons and ``run.json`` record (None if a file is missing)."""

        run = self._find(run_id)
        comparisons = run.path / COMPARISONS
        record = _record(run.path)
        return {
            "id": run.run_id,
            "label": run.label,
            "path": str(run.path),
            "summary": corpus_summary(record),
            "scores": read_csv(run.path / SCORES),
            "comparisons": read_csv(comparisons) if comparisons.is_file() else [],
            "record": record,
            "calibration": (run.path / CALIBRATION).is_file(),
        }

    def calibration(self, run_id: str) -> Path:
        """The run's reliability-diagram image (it may not exist)."""

        return self._find(run_id).path / CALIBRATION


def _record(folder: Path) -> dict[str, Any] | None:
    path = folder / RUN_RECORD
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text())
    return record
