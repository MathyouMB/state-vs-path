"""The evaluation script's pieces on real Metrica data, with a cheap stand-in distance.

The full run (six distance functions over every cross-match pair) takes minutes, so it is
not run here; the rankings below use a one-number distance so every downstream step
(forecasts, comparisons, CSVs, calibration figure) runs on the real labelled corpus.
"""

import csv
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from evaluation.protocol import cross_match_rankings, key_of
from nearest_neighbor_retrieval_algorithms.brute_force import BruteForceRetriever
from soccer_situation_domain.situation import Situation

ROOT = Path(__file__).resolve().parents[2]
REAL_GAMES = ROOT / "data/raw/metrica/data"
needs_data = pytest.mark.skipif(not REAL_GAMES.is_dir(), reason="Metrica raw data not downloaded")


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "evaluate_retrieval", ROOT / "scripts/evaluate_retrieval.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def last_ball_x_distance(a: Situation, b: Situation) -> float:
    return abs(float(a.tracking.ball[-1, 0]) - float(b.tracking.ball[-1, 0]))


@needs_data
def test_corpus_is_labelled_complete_and_accounts_for_every_exclusion() -> None:
    script = load_script()
    corpus = script.build_corpus(REAL_GAMES, script.GAMES)
    keys = [key_of(w.situation) for w in corpus.windows]
    assert len(keys) == len(set(keys)) > 200
    assert set(corpus.outcomes) == set(keys)
    assert {match for match, _ in keys} == set(script.GAMES)
    assert corpus.excluded["possession ended inside the 5 s window"] > 0

    by_name = {t.name: t for t in script.targets(corpus.outcomes)}
    assert set(by_name) == {"next_action", "possession_end", "final_third"}
    for target in by_name.values():
        seen = {v for v in target.labels.values() if v is not None}
        assert len(seen) >= 2, target.name  # every target has real variation


@needs_data
def test_downstream_steps_run_on_real_labels(tmp_path: Path) -> None:
    script = load_script()
    corpus = script.build_corpus(REAL_GAMES, script.GAMES)
    situations = [w.situation for w in corpus.windows]
    rankings = {
        "ball": cross_match_rankings(situations, last_ball_x_distance, BruteForceRetriever(), 60)
    }
    keys = [key_of(s) for s in situations]

    results, compared = {}, {}
    for target in script.targets(corpus.outcomes):
        results[target.name] = {
            k: script.forecast_all(target, rankings, keys, k, 1.0) for k in (5, 20)
        }
        compared[target.name] = script.comparisons(results[target.name][20])
        assert {(m, b) for _, m, b, _ in compared[target.name]} == {("ball", "base_rate")}
        for scored in results[target.name][20].values():
            assert 0 <= scored.brier.mean() <= 2

    script.write_csvs(tmp_path, results, compared)
    with (tmp_path / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["method"] for r in rows} == {"base_rate", "ball"}
    assert len(rows) == 3 * 2 * 2  # targets x k values x methods

    final_third = next(t for t in script.targets(corpus.outcomes) if t.name == "final_third")
    fig = script.calibration_figure(results["final_third"][20], final_third, 20)
    fig.savefig(tmp_path / "calibration.png")
    assert (tmp_path / "calibration.png").read_bytes()[:4] == b"\x89PNG"
