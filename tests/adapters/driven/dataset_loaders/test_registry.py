from pathlib import Path

import pytest

from dataset_loaders import DATASETS, SYNTHETIC_DATASETS, raw_sources


def test_an_unknown_dataset_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown datasets"):
        raw_sources(tmp_path, ["skillcorner"])


def test_synthetic_play_is_prepared_only_when_asked_for(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown datasets"):
        raw_sources(tmp_path, ["grf"])


def test_corpus_datasets_are_not_prepared_as_synthetic_play(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown datasets"):
        raw_sources(tmp_path, ["metrica"], synthetic=True)


def test_synthetic_registry_is_google_research_football_only() -> None:
    names = list(SYNTHETIC_DATASETS)

    assert names == ["grf"]  # D15, D33


def test_registry_has_exactly_the_closed_corpus() -> None:
    names = list(DATASETS)

    assert names == ["metrica", "idsse", "pff", "soccertrack"]  # D9


def test_registry_lists_only_metrica_games_present(tmp_path: Path) -> None:
    (tmp_path / "metrica" / "data" / "Sample_Game_2").mkdir(parents=True)
    (tmp_path / "metrica" / "data" / "Sample_Game_3").mkdir()  # another format: not listed

    games = DATASETS["metrica"].list_matches(tmp_path)

    assert games == ["Sample_Game_2"]


def test_the_chosen_datasets_are_sources_in_the_order_given(tmp_path: Path) -> None:
    (tmp_path / "metrica" / "data" / "Sample_Game_1").mkdir(parents=True)

    sources = raw_sources(tmp_path, ["pff", "metrica"])

    assert [source.dataset for source in sources] == ["pff", "metrica"]
    assert [list(source.list_matches()) for source in sources] == [[], ["Sample_Game_1"]]
