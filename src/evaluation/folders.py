"""Evaluation folders: one timestamped folder per evaluation, with its metadata.

Every ``stratalign evaluate`` writes a new folder, so earlier results are never
overwritten and any number of evaluations can be kept and compared::

    outputs/evaluations/
        2026-11-28_10-15-02/                 one evaluation (``--name`` adds a suffix)
            evaluation.json                  metadata about the whole evaluation
            scores.csv, comparisons.csv,     the run on every chosen dataset ("all")
            calibration.png, run.json
            without_soccertrack/             the D8 rerun, when SoccerTrack is included
                scores.csv, ...

``evaluation.json`` is written when the evaluation starts (status ``running``) and
rewritten when it ends (``complete``, ``failed`` or ``interrupted``), so an evaluation
that stopped early is recognisable. It records::

    schema_version   1
    id               the folder name
    name             the --name given, or null
    status           running | complete | failed | interrupted
    started_at       ISO 8601, local time with offset
    finished_at      (null while running)
    duration_seconds (null while running)
    command          the command line, as typed
    git              {"commit", "branch", "dirty"}: the code that ran (null outside git).
                     ``dirty`` is true when tracked files had uncommitted changes.
    versions         Python and the packages that affect results
    corpus_dir       the prepared corpus read
    datasets         the datasets evaluated, in order
    config           every setting (``EvaluationConfig``)
    runs             [{"id", "folder", "matches", "situations", "ranking_seconds"}]
    error            the error message if it failed, else null

The run on every chosen dataset has the id ``all`` and lives in the folder itself
(``"folder": "."``); a D8 rerun has the id and folder ``without_soccertrack``.

``stratalign benchmark`` keeps its runs the same way (D17): a timestamped folder under
``outputs/benchmarks/`` with the same record, written to ``benchmark.json``
(``write_record(..., filename=BENCHMARK_FILE)``) and with ``config`` holding the
benchmark's settings.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from importlib import metadata as package_metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .run import EvaluationResult

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

SCHEMA_VERSION = 1
METADATA_FILE = "evaluation.json"
BENCHMARK_FILE = "benchmark.json"
ALL_RUN_ID = "all"
TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
VERSIONED_PACKAGES = ("stratalign2", "numpy", "numba", "kloppy")
MAX_FOLDER_ATTEMPTS = 999
GIT_TIMEOUT_SECONDS = 10

RUNNING, COMPLETE, FAILED, INTERRUPTED = "running", "complete", "failed", "interrupted"


def slug(name: str) -> str:
    """A folder-safe form of a run name: lower case, words joined by ``-``."""

    cleaned = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not cleaned:
        raise ValueError(f"name {name!r} has no letters or digits")
    return cleaned


def new_evaluation_dir(parent: Path, name: str | None = None, now: datetime | None = None) -> Path:
    """Create and return a new, empty folder ``<parent>/<timestamp>[_<name>]``.

    Two evaluations started in the same second get ``-2``, ``-3``, ... appended.
    """

    stem = (now or datetime.now()).strftime(TIMESTAMP_FORMAT)
    if name is not None:
        stem = f"{stem}_{slug(name)}"
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, MAX_FOLDER_ATTEMPTS + 1):
        folder = parent / (stem if attempt == 1 else f"{stem}-{attempt}")
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(f"could not create a new folder for {stem} in {parent}")


def _git(args: Sequence[str], cwd: Path) -> str | None:
    # Drop GIT_DIR and friends (set inside git hooks, for example), so the answer is
    # about the repository that contains ``cwd`` and nothing else.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=GIT_TIMEOUT_SECONDS,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def git_state(cwd: Path | None = None) -> dict[str, Any] | None:
    """The commit, branch and whether tracked files are modified; None outside git."""

    where = Path(cwd or Path.cwd())
    commit = _git(["rev-parse", "HEAD"], where)
    if commit is None:
        return None
    status = _git(["status", "--porcelain", "--untracked-files=no"], where)
    return {
        "commit": commit,
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], where),
        "dirty": bool(status) if status is not None else None,
    }


def versions() -> dict[str, str | None]:
    """Python's version and those of the packages that can change results or speed."""

    found: dict[str, str | None] = {"python": platform.python_version()}
    for package in VERSIONED_PACKAGES:
        try:
            found[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            found[package] = None
    return found


def start_record(
    folder: Path,
    *,
    name: str | None,
    command: str,
    corpus_dir: Path,
    datasets: Sequence[str],
    config: DataclassInstance,
    git: dict[str, Any] | None,
    started_at: datetime | None = None,
) -> dict[str, Any]:
    """The metadata of an evaluation that is just starting (status ``running``).

    ``config`` is the run's settings: an ``EvaluationConfig``, or a benchmark's settings.
    """

    return {
        "schema_version": SCHEMA_VERSION,
        "id": Path(folder).name,
        "name": name,
        "status": RUNNING,
        "started_at": (started_at or datetime.now()).astimezone().isoformat(timespec="seconds"),
        "finished_at": None,
        "duration_seconds": None,
        "command": command,
        "git": git,
        "versions": versions(),
        "corpus_dir": str(corpus_dir),
        "datasets": list(datasets),
        "config": json.loads(json.dumps(asdict(config))),  # tuples become lists, as on disk
        "runs": [],
        "error": None,
    }


def run_summary(run_id: str, result: EvaluationResult) -> dict[str, Any]:
    """One finished run, for the ``runs`` list of ``evaluation.json``."""

    return {
        "id": run_id or ALL_RUN_ID,
        "folder": run_id or ".",
        "matches": len(result.corpus.matches),
        "situations": len(result.corpus.situations),
        "ranking_seconds": round(sum(result.ranking_seconds.values()), 1),
    }


def finish_record(
    record: dict[str, Any], status: str, error: str | None = None, now: datetime | None = None
) -> dict[str, Any]:
    """The record with its end time, duration, final status and error filled in."""

    if status not in (COMPLETE, FAILED, INTERRUPTED):
        raise ValueError(f"not a final status: {status!r}")
    finished = (now or datetime.now()).astimezone()
    started = datetime.fromisoformat(record["started_at"])
    return {
        **record,
        "status": status,
        "finished_at": finished.isoformat(timespec="seconds"),
        "duration_seconds": round((finished - started).total_seconds(), 1),
        "error": error,
    }


def write_record(folder: Path, record: dict[str, Any], filename: str = METADATA_FILE) -> Path:
    """Write the record (``evaluation.json`` by default) into the folder, replacing it."""

    path = Path(folder) / filename
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)  # readers never see a half-written file
    return path


def read_record(folder: Path, filename: str = METADATA_FILE) -> dict[str, Any] | None:
    """The folder's record (``evaluation.json`` by default), or None if it has none."""

    path = Path(folder) / filename
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text())
    return record
