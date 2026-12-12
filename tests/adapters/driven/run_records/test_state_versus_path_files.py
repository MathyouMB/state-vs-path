import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation import run_grid
from run_records import GRID_FILE, SANITY_FILE, TABLES_FILE, write_state_versus_path
from situation_corpus import EvaluationCorpus
from soccer_situation_domain import (
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)

METHODS = ("ball/last_frame", "ball/aligned_full")


def corpus() -> EvaluationCorpus:
    rng = np.random.default_rng(0)
    situations = []
    for match in ("A", "B", "C"):
        for number in range(6):
            ball = np.cumsum(rng.normal(size=(10, 2)), axis=0)
            tracking = TrackingSequence(
                np.arange(10) * 0.04, ball, np.zeros((10, 1, 2)), np.zeros((10, 1, 2))
            )
            situations.append(Situation(f"{match}-{number}", match, 1, tracking))

    outcomes = {
        situation_key(each): SituationOutcome(
            next_action=list(NextAction)[number % 2],
            possession_end=list(PossessionEnd)[number % 3],
            reaches_final_third=bool(number % 2),
        )
        for number, each in enumerate(situations)
    }
    return EvaluationCorpus(
        situations=tuple(situations),
        outcomes=outcomes,
        teams={situation_key(each): "Home" for each in situations},
        datasets=dict.fromkeys("ABC", "metrica"),
        excluded_by_match={match: Counter() for match in "ABC"},
    )


def test_writes_the_grid_the_tables_and_the_sanity_check(tmp_path: Path) -> None:
    result = run_grid(corpus(), METHODS, k=2, max_neighbours=4)

    written = write_state_versus_path(result, [], [], "a summary", tmp_path)

    with (tmp_path / GRID_FILE).open() as file:
        rows = list(csv.DictReader(file))
    tables = (tmp_path / TABLES_FILE).read_text()
    sanity = json.loads((tmp_path / SANITY_FILE).read_text())
    assert [path.name for path in written] == [GRID_FILE, TABLES_FILE, SANITY_FILE]
    assert len(rows) == 3 * 4  # base rate and two methods, three targets and the mean
    for row in rows:
        if row["target"] != "mean":
            gain = float(row["base_rate_brier"]) - float(row["retrieval_brier"])
            assert float(row["brier_gain"]) == gain
    assert tables.count("| Global base rate | 0 | 0 | 0 | 0 |") == 4
    assert "a summary" in tables
    assert set(sanity["seconds"]) == set(METHODS)
