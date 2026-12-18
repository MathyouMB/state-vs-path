"""The files of E4, the feature ablation (``experiments/e4/e4-no-a-correction/PROTOCOL.md``): a
cache of each config's per-situation scores, so that an interrupted run resumes, and the CSV
and JSON files of its results."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from evaluation import ConfigScores, TargetScores

SCORE_ARRAYS = ("brier", "log_loss", "base_brier", "base_log_loss")


class ScoreCache:
    """Each config's per-situation scores, one ``<key>.npz`` per config in ``folder``, and
    each unsupported config's reason, in ``<key>.unsupported.json``."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def scores_path(self, key: str) -> Path:
        return self.folder / f"{key}.npz"

    def unsupported_path(self, key: str) -> Path:
        return self.folder / f"{key}.unsupported.json"

    def load(self, key: str) -> ConfigScores | None:
        """The cached scores of config ``key``, or None if it was never scored."""

        path = self.scores_path(key)
        if not path.exists():
            return None

        with np.load(path) as stored:
            by_target = {}
            for target in [str(name) for name in stored["targets"]]:
                matches, ids = stored[f"{target}.matches"], stored[f"{target}.ids"]
                keys = tuple(
                    (str(match), str(situation_id))
                    for match, situation_id in zip(matches, ids, strict=True)
                )
                arrays = [stored[f"{target}.{name}"] for name in SCORE_ARRAYS]
                by_target[target] = TargetScores(keys, *arrays)

            return ConfigScores(by_target, float(stored["ranking_seconds"]))

    def save(self, key: str, scores: ConfigScores) -> None:
        """Keep config ``key``'s scores, written whole or not at all."""

        arrays: dict[str, Any] = {
            "targets": np.array(list(scores.by_target)),
            "ranking_seconds": np.array(scores.ranking_seconds),
        }
        for target, target_scores in scores.by_target.items():
            arrays[f"{target}.matches"] = np.array([match for match, _ in target_scores.keys])
            arrays[f"{target}.ids"] = np.array(
                [situation_id for _, situation_id in target_scores.keys]
            )
            for name in SCORE_ARRAYS:
                arrays[f"{target}.{name}"] = getattr(target_scores, name)

        temporary = self.folder / f"{key}.tmp.npz"
        np.savez(temporary, **arrays)
        temporary.replace(self.scores_path(key))

    def load_unsupported(self, key: str) -> dict[str, Any] | None:
        path = self.unsupported_path(key)
        return json.loads(path.read_text()) if path.exists() else None

    def save_unsupported(self, key: str, reason: str, situations: int) -> None:
        record = {"reason": reason, "undefined_situations": situations}
        self.unsupported_path(key).write_text(json.dumps(record, indent=2) + "\n")


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    """Write ``rows`` as a CSV file with the first row's keys as its header."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV file written by ``write_rows``."""

    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, value: object) -> Path:
    """Write ``value`` as indented JSON, replacing the file whole."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def write_config(folder: Path, key: str, mapping: Mapping[str, object]) -> Path:
    """Write a distance config as ``<key>.json``, in the form of ``stratalign spec``."""

    return write_json(Path(folder) / f"{key}.json", mapping)
