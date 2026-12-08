import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation import BASE, EvaluationConfig, EvaluationResult, evaluate
from evaluation.methods import BALL
from evaluation_browser.results import Results
from run_records import (
    COMPLETE,
    finish_record,
    run_summary,
    start_record,
    write_record,
    write_result,
)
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


def test_run_summary_names_the_run_and_its_folder() -> None:
    corpus = EvaluationCorpus((), {}, {}, {}, {"A": Counter()})
    result = EvaluationResult(EvaluationConfig(), corpus, {}, {"ball": 1.24, "interaction": 2.0})

    everything = run_summary("", result)
    subset = run_summary("without_soccertrack", result)

    assert everything == {
        "id": "all",
        "folder": ".",
        "matches": 0,
        "situations": 0,
        "ranking_seconds": 3.2,
    }
    assert subset["folder"] == "without_soccertrack"


def test_the_evaluation_browser_reads_back_what_was_written(tmp_path: Path) -> None:
    result = evaluate(corpus(), SMALL)
    folder = tmp_path / "2026-12-08_10-00-00_small"
    record = start_record(
        folder,
        name="Small",
        command="stratalign evaluate --methods ball",
        corpus_dir=tmp_path,
        datasets=["metrica", "idsse"],
        config=SMALL,
        git=None,
    )
    write_result(result, evaluation_calibration(result), folder)
    record["runs"].append(run_summary("", result))
    write_record(folder, finish_record(record, COMPLETE))

    (evaluation,) = Results(tmp_path).evaluation_listing()
    run = Results(tmp_path).run(evaluation["runs"][0]["id"])

    assert (evaluation["label"], evaluation["status"]) == ("Small", "complete")
    assert (evaluation["methods"], evaluation["datasets"]) == (["ball"], ["metrica", "idsse"])
    assert run["summary"] == {"datasets": ["metrica", "idsse"], "matches": 3, "situations": 24}
    assert {row["method"] for row in run["scores"]} == {BASE, BALL}
    assert all(isinstance(row["brier"], float) for row in run["scores"])
    assert {row["baseline"] for row in run["comparisons"]} == {BASE}
    assert run["calibration"]
