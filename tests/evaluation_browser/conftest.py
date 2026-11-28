"""Shared fixtures for the evaluation browser tests: a small evaluation folder on disk."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

SCORES = """target,method,k,n,brier,log_loss
final_third,base_rate,,120,0.5,0.69
final_third,ball,5,120,0.4,0.6
final_third,interaction,5,120,0.38,0.58
final_third,base_rate,,120,0.5,0.69
final_third,ball,20,120,0.35,0.55
final_third,interaction,20,120,0.36,nan
"""

COMPARISONS = """target,metric,method,baseline,mean_diff,ci_low,ci_high
final_third,brier,ball,base_rate,-0.15,-0.2,-0.1
final_third,brier,interaction,ball,0.01,-0.002,0.02
"""

RECORD: dict[str, Any] = {
    "config": {"methods": ["ball", "interaction"], "targets": ["final_third"], "k": 20},
    "corpus": {
        "matches": {"metrica": ["Sample_Game_1", "Sample_Game_2"], "soccertrack": ["117092"]},
        "situations": 120,
        "situations_by_dataset": {"metrica": 80, "soccertrack": 40},
        "excluded": {"rejected by extraction: too_short": 9},
    },
    "ranking_seconds": {"ball": 1.5, "interaction": 4.0},
}

PNG = b"\x89PNG\r\n\x1a\n not really an image"


def _write_run(folder: Path, record: dict[str, Any] | None = RECORD) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scores.csv").write_text(SCORES)
    (folder / "comparisons.csv").write_text(COMPARISONS)
    (folder / "calibration.png").write_bytes(PNG)
    if record is not None:
        (folder / "run.json").write_text(json.dumps(record))


@pytest.fixture
def evaluation_dir(tmp_path: Path) -> Path:
    """A top run with every file, and a D8 rerun without SoccerTrack in a subfolder."""

    root = tmp_path / "evaluation"
    _write_run(root)
    rerun = copy.deepcopy(RECORD)
    rerun["corpus"]["matches"] = {"metrica": ["a", "b"]}
    _write_run(root / "without_soccertrack", rerun)
    (root / "notes").mkdir()  # a folder that is not a run
    return root


@pytest.fixture
def write_run() -> Callable[[Path], None]:
    """Write a complete run (every file, with the sample record) into a folder."""

    return _write_run
