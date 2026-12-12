import csv
import json
from pathlib import Path

import pytest

from cli.main import build_parser, main
from evaluation import ALL_METHODS, DEVELOPMENT_MATCHES, TEST_MATCHES
from prepared_corpus import write_match
from situation_corpus import CORPUS_DATASETS

from .conftest import synthetic_match

DEVELOPMENT = {
    "metrica": "Sample_Game_2",
    "idsse": "DFL-MAT-J03WMX",
    "pff": "10513",
    "soccertrack": "118576",
}
TEST = {"metrica": "Sample_Game_1", "pff": "10505"}
METHODS = ["ball/last_frame", "multi_agent/aligned_last_1s", "interaction/aligned_last_0.2s"]


@pytest.fixture(scope="module")
def split_corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("split_corpus")
    matches = [*DEVELOPMENT.items(), *TEST.items()]
    for seed, (dataset, match_id) in enumerate(matches):
        write_match(synthetic_match(match_id, seed=seed), dataset, path)
    return path


def test_defaults() -> None:
    args = build_parser().parse_args(["state-versus-path"])

    assert args.methods == list(ALL_METHODS)
    assert args.retriever == "cascade"


def test_the_run_reads_the_development_matches_only(
    split_corpus_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["state-versus-path", "--corpus", str(split_corpus_dir), "--output-dir", str(tmp_path)]

    exit_code = main([*argv, "--workers", "1", "--methods", *METHODS])
    out = capsys.readouterr().out
    record = json.loads((tmp_path / "evaluation.json").read_text())
    with (tmp_path / "grid.csv").open() as file:
        rows = list(csv.DictReader(file))
    sanity = json.loads((tmp_path / "sanity.json").read_text())
    assert set(DEVELOPMENT.values()) <= DEVELOPMENT_MATCHES
    assert set(TEST.values()) <= TEST_MATCHES
    assert sorted(CORPUS_DATASETS) == sorted(DEVELOPMENT)
    assert exit_code == 0
    assert "Development matches only (D39): 4 matches" in out
    assert record["status"] == "complete"
    assert set(record["config"]["matches"]) == DEVELOPMENT_MATCHES
    assert {row["method"] for row in rows} == {"base_rate", *METHODS}
    assert {row["target"] for row in rows} == {
        "next_action",
        "possession_end",
        "final_third",
        "mean",
    }
    assert [frames["method"] for frames in sanity["frames"]] == METHODS
