import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation import BASE, EvaluationConfig, evaluate
from evaluation.methods import BALL
from run_records import write_result
from situation_corpus import EvaluationCorpus
from soccer_situation_domain import (
    NextAction,
    PossessionEnd,
    Situation,
    SituationOutcome,
    TrackingSequence,
    situation_key,
)
from visualization import evaluation_calibration

ACTIONS, ENDS = list(NextAction), list(PossessionEnd)


def situation(match: str, i: int, rng: np.random.Generator) -> Situation:
    n = 8
    ball = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    seq = TrackingSequence(
        np.arange(n, dtype=np.float64) * 0.04, ball, np.zeros((n, 1, 2)), np.zeros((n, 1, 2))
    )
    return Situation(id=f"{match}-{i}", match_id=match, period=1, tracking=seq)


def corpus(datasets: dict[str, str] | None = None, per_match: int = 8) -> EvaluationCorpus:
    """Synthetic situations with outcomes; ball-only DTW can rank them."""

    datasets = datasets or {"A": "metrica", "B": "metrica", "C": "idsse"}
    rng = np.random.default_rng(0)
    situations = tuple(situation(m, i, rng) for m in datasets for i in range(per_match))
    outcomes = {
        situation_key(s): SituationOutcome(
            next_action=ACTIONS[i % 4],
            possession_end=None if i == 3 else ENDS[(i // 2) % 4],  # one undefined label
            reaches_final_third=bool(i % 3),
        )
        for i, s in enumerate(situations)
    }
    return EvaluationCorpus(
        situations=situations,
        outcomes=outcomes,
        teams={situation_key(s): "Home" for s in situations},
        datasets=dict(datasets),
        excluded_by_match={m: Counter({"some reason": 1}) for m in datasets},
    )


SMALL = EvaluationConfig(
    methods=(BALL,), classifiers=(), k=3, k_grid=(1, 3), max_neighbours=6, workers=1
)


def test_write_result_writes_every_file(tmp_path: Path) -> None:
    result = evaluate(corpus(), SMALL)

    written = write_result(result, evaluation_calibration(result), tmp_path / "out")
    with (tmp_path / "out" / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    record = json.loads((tmp_path / "out" / "run.json").read_text())

    assert [p.name for p in written] == [
        "scores.csv",
        "comparisons.csv",
        "calibration.png",
        "run.json",
    ]
    assert len(rows) == 3 * 2 * 2  # targets x k values x (base rate, ball)
    assert {r["k"] for r in rows if r["method"] == BASE} == {""}
    assert (tmp_path / "out" / "calibration.png").read_bytes()[:4] == b"\x89PNG"
    assert record["config"]["methods"] == ["ball"]
    assert record["corpus"]["situations"] == 24
    assert record["corpus"]["matches"] == {"metrica": ["A", "B"], "idsse": ["C"]}


def test_no_calibration_figure_without_the_final_third_target(tmp_path: Path) -> None:
    config = EvaluationConfig(
        methods=(BALL,),
        classifiers=(),
        targets=("next_action",),
        k=3,
        k_grid=(3,),
        max_neighbours=6,
    )
    result = evaluate(corpus(), config)

    names = [p.name for p in write_result(result, evaluation_calibration(result), tmp_path)]

    assert "calibration.png" not in names
