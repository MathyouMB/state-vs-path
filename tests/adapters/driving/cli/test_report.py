import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from cli.main import main
from evaluation import (
    BenchmarkConfig,
    BenchmarkResult,
    EvaluationConfig,
    EvaluationResult,
    SizeResult,
    evaluate,
)
from run_records import (
    ALL_RUN_ID,
    finish_record,
    hardware_info,
    run_summary,
    start_record,
    write_benchmark,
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

HYBRID_FOLDS = {
    match: {
        "end_state_weight": weight,
        "end_state_spread": 7.5,
        "dtw_spread": 8.0,
        "validation_brier:0.5": 0.41,
        "validation_brier:1": 0.40,
    }
    for match, weight in (("A", 1.0), ("B", 1.0), ("C", 0.5))
}


def corpus() -> EvaluationCorpus:
    """Ball-only situations in three matches, with outcomes."""

    rng = np.random.default_rng(0)
    situations = []
    for match in ("A", "B", "C"):
        for i in range(8):
            ball = np.cumsum(rng.normal(size=(8, 2)), axis=0)
            tracking = TrackingSequence(
                np.arange(8) * 0.04, ball, np.zeros((8, 1, 2)), np.zeros((8, 1, 2))
            )
            situations.append(Situation(f"{match}-{i}", match, 1, tracking))

    actions, ends = list(NextAction), list(PossessionEnd)
    return EvaluationCorpus(
        situations=tuple(situations),
        outcomes={
            situation_key(s): SituationOutcome(actions[i % 4], ends[i % 4], bool(i % 3))
            for i, s in enumerate(situations)
        },
        teams={situation_key(s): "Home" for s in situations},
        datasets=dict.fromkeys(("A", "B", "C"), "metrica"),
        excluded_by_match={match: Counter() for match in ("A", "B", "C")},
    )


def evaluation_folder(tmp_path: Path) -> Path:
    """A finished evaluation of ball, with made-up hybrid weights as its fitted parameters."""

    config = EvaluationConfig(
        methods=("ball",),
        classifiers=(),
        k=3,
        k_grid=(3,),
        max_neighbours=6,
        bootstrap_resamples=20,
    )
    result: EvaluationResult = evaluate(corpus(), config)
    result = replace(result, fold_parameters={"end_state_hybrid": HYBRID_FOLDS})

    folder = tmp_path / "evaluation"
    record = start_record(
        folder,
        name=None,
        command="stratalign evaluate",
        corpus_dir=tmp_path,
        datasets=["metrica"],
        config=config,
        git=None,
    )
    write_result(result, None, folder)
    record["runs"].append(run_summary("", result))
    write_record(folder, finish_record(record, "complete"))
    return folder


def benchmark_folder(tmp_path: Path, method: str, latencies: dict[int, float]) -> Path:
    folder = tmp_path / f"benchmark-{method}"
    config = BenchmarkConfig(method=method, sizes=tuple(latencies))
    sizes = [
        SizeResult(size, 125, size, 0, 1.0, 1000, ms, ms, ms, 0.1, 0.1, 5, 0.9, 0.9, 1, True, 10)
        for size, ms in latencies.items()
    ]
    write_benchmark(BenchmarkResult(config, sizes), hardware_info(), folder)
    return folder


def test_report_writes_tables_figures_and_raw_files(tmp_path: Path) -> None:
    evaluation = evaluation_folder(tmp_path)
    benchmark = benchmark_folder(tmp_path, "ball", {24: 1.5, 240: 6.0})

    status = main(
        [
            "report",
            "--evaluation",
            str(evaluation),
            "--benchmarks",
            str(benchmark),
            "--latency-size",
            "24",
        ]
    )

    out = evaluation / "report"
    run = out / ALL_RUN_ID
    with (run / "methods.csv").open() as handle:
        methods = {row["method"]: row for row in csv.DictReader(handle)}
    with (run / "hybrid_weights.csv").open() as handle:
        weights = list(csv.DictReader(handle))
    report = (out / "report.md").read_text()
    assert status == 0
    assert set(methods) == {"base_rate", "ball"}
    assert float(methods["ball"]["brier_improvement_over_ball"]) == 0.0
    assert methods["ball"]["ranking_ms_per_query"] != ""
    assert [(w["end_state_weight"], w["held_out_matches"]) for w in weights] == [
        ("0.5", "1"),
        ("1.0", "2"),
    ]
    assert (out / "latency.csv").exists()
    assert {p.name for p in run.glob("*.png")} == {
        "accuracy_by_method.png",
        "accuracy_vs_latency.png",
        "latency_vs_corpus_size.png",
        "hybrid_weights.png",
    }
    assert "## Run `all`: 3 matches, 24 situations, k = 3" in report
    assert "| ball | 24 | 1.5 |" in report
    assert "median 1" in report


def test_report_without_benchmarks_has_no_latency(tmp_path: Path) -> None:
    evaluation = evaluation_folder(tmp_path)

    main(["report", "--evaluation", str(evaluation), "--out", str(tmp_path / "out")])

    assert not (tmp_path / "out" / "latency.csv").exists()
    assert not (tmp_path / "out" / ALL_RUN_ID / "accuracy_vs_latency.png").exists()
    assert (tmp_path / "out" / "report.md").exists()
