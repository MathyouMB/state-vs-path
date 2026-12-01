"""What the browser serves: the evaluations on disk, their runs, and each run's files.

``stratalign evaluate`` writes each **evaluation** into its own timestamped folder under
``outputs/evaluations/`` (``evaluation.folders``), with an ``evaluation.json`` describing
it. Inside, the evaluation's **runs**: the run on every chosen dataset in the folder
itself (``scores.csv``, ``comparisons.csv``, ``calibration.png``, ``run.json``), and under
D8 a rerun without SoccerTrack in a subfolder. A run is any folder, the evaluation's own
or one directly inside it, that holds a ``scores.csv``. The evaluation's own run is called
``all``; the others are called by their folder name.

``Results`` is pointed at either:

- a folder of evaluations (``outputs/evaluations``): every folder directly inside it that
  has an ``evaluation.json`` or a ``scores.csv`` is an evaluation, newest first. A run's ID
  is ``<evaluation>/<run>``, for example ``2026-11-28_10-15-02/without_soccertrack``; or
- a single evaluation folder (one with its own ``scores.csv`` or ``evaluation.json``, such
  as the older ``outputs/evaluation``). Its run IDs are just ``all``, ``without_...``.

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
EVALUATION_RECORD = "evaluation.json"  # written by evaluation.folders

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
    """One evaluation run: its ID, the folder its files are in, and its evaluation.

    ``run_id`` is unique across everything ``Results`` serves; ``local_id`` is the run's
    name within its evaluation (``all``, ``without_soccertrack``).
    """

    run_id: str
    path: Path
    evaluation_id: str = ""
    local_id: str = ""

    @property
    def label(self) -> str:
        return run_label(self.local_id or self.run_id)


@dataclass(frozen=True)
class Evaluation:
    """One evaluation folder: its ID (the folder name), path and ``evaluation.json``."""

    evaluation_id: str
    path: Path
    record: dict[str, Any] | None
    prefix: str = ""  # put before each run's local ID to make its run_id

    @property
    def label(self) -> str:
        return evaluation_label(self.evaluation_id, self.record)

    def runs(self) -> list[Run]:
        """The evaluation's own run first (if it has one), then its subfolders' by name."""

        def run(local_id: str, path: Path) -> Run:
            return Run(f"{self.prefix}{local_id}", path, self.evaluation_id, local_id)

        top = [run(ROOT_RUN_ID, self.path)] if (self.path / SCORES).is_file() else []
        # a subfolder named like the top run would be ambiguous, so it is skipped
        subfolder_runs = [
            run(folder.name, folder)
            for folder in sorted(self.path.iterdir())
            if folder.name != ROOT_RUN_ID and folder.is_dir() and (folder / SCORES).is_file()
        ]
        return top + subfolder_runs


def evaluation_label(evaluation_id: str, record: dict[str, Any] | None) -> str:
    """The evaluation's ``--name`` if it has one, else its folder name."""

    name = (record or {}).get("name")
    return str(name) if name else evaluation_id


def evaluation_summary(evaluation: Evaluation) -> dict[str, Any]:
    """What the sidebar shows about an evaluation, from its ``evaluation.json``."""

    record = evaluation.record or {}
    config = record.get("config") or {}
    git = record.get("git") or {}
    return {
        "id": evaluation.evaluation_id,
        "label": evaluation.label,
        "name": record.get("name"),
        "status": record.get("status"),
        "started_at": record.get("started_at"),
        "duration_seconds": record.get("duration_seconds"),
        "datasets": record.get("datasets", []),
        "methods": config.get("methods", []),
        "commit": git.get("commit"),
        "dirty": git.get("dirty"),
        "error": record.get("error"),
        "has_record": evaluation.record is not None,
    }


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

    with path.open(newline="") as csv_file:
        return [
            {column: _cell(column, value) for column, value in row.items()}
            for row in csv.DictReader(csv_file)
        ]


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
    """The evaluations ``stratalign evaluate`` wrote: a folder of them, or a single one.

    Nothing is cached: the files are small, and a new evaluation shows up on the next
    request.
    """

    def __init__(self, evaluation_dir: Path) -> None:
        self.evaluation_dir = Path(evaluation_dir)

    @property
    def single(self) -> bool:
        """True when the folder is one evaluation rather than a folder of them."""

        root = self.evaluation_dir
        return (root / SCORES).is_file() or (root / EVALUATION_RECORD).is_file()

    def evaluations(self) -> list[Evaluation]:
        """Every evaluation, newest first (by start time, else folder name)."""

        root = self.evaluation_dir
        if not root.is_dir():
            return []
        if self.single:
            return [Evaluation(root.name, root, _json(root / EVALUATION_RECORD))]
        found = [
            Evaluation(
                folder.name, folder, _json(folder / EVALUATION_RECORD), prefix=f"{folder.name}/"
            )
            for folder in root.iterdir()
            if folder.is_dir()
            and ((folder / EVALUATION_RECORD).is_file() or (folder / SCORES).is_file())
        ]

        def newest_first(evaluation: Evaluation) -> tuple[str, str]:
            return (
                str((evaluation.record or {}).get("started_at") or ""),
                evaluation.evaluation_id,
            )

        return sorted(found, key=newest_first, reverse=True)

    def runs(self) -> list[Run]:
        """Every run of every evaluation, in ``evaluations()`` order."""

        return [run for evaluation in self.evaluations() for run in evaluation.runs()]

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

    def evaluation_listing(self) -> list[dict[str, Any]]:
        """Every evaluation, newest first, with its runs (an unfinished one may have none)."""

        return [
            {
                **evaluation_summary(evaluation),
                "runs": [
                    {
                        "id": run.run_id,
                        "local_id": run.local_id,
                        "label": run.label,
                        **corpus_summary(_record(run.path)),
                    }
                    for run in evaluation.runs()
                ],
            }
            for evaluation in self.evaluations()
        ]

    def run(self, run_id: str) -> dict[str, Any]:
        """One run's scores, comparisons and ``run.json`` record (None if a file is missing),
        with its evaluation's ``evaluation.json`` (None if it has none)."""

        run = self._find(run_id)
        evaluation = next(
            candidate
            for candidate in self.evaluations()
            if candidate.evaluation_id == run.evaluation_id
        )
        comparisons = run.path / COMPARISONS
        record = _record(run.path)
        return {
            "id": run.run_id,
            "local_id": run.local_id,
            "label": run.label,
            "path": str(run.path),
            "summary": corpus_summary(record),
            "scores": read_csv(run.path / SCORES),
            "comparisons": read_csv(comparisons) if comparisons.is_file() else [],
            "record": record,
            "calibration": (run.path / CALIBRATION).is_file(),
            "evaluation": {
                "id": evaluation.evaluation_id,
                "label": evaluation.label,
                "record": evaluation.record,
            },
        }

    def calibration(self, run_id: str) -> Path:
        """The run's reliability-diagram image (it may not exist)."""

        return self._find(run_id).path / CALIBRATION


def _json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def _record(folder: Path) -> dict[str, Any] | None:
    return _json(folder / RUN_RECORD)
