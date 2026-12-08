from pathlib import Path

import numpy as np
import pytest

from dataset_loaders import prepare
from dataset_loaders.prepare import PrepareStep, prepare_corpus
from dataset_loaders.sources.registry import DATASETS, SYNTHETIC_DATASETS, Dataset
from prepared_corpus.matches import read_match
from soccer_situation_domain.match import HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import TrackingSequence


def match(match_id: str) -> Match:
    """Two frames of one player a side, and one pass."""

    tracking = TrackingSequence(
        timestamps=np.array([0.0, 0.04]),
        ball=np.array([[0.0, 0.0], [1.0, 2.0]]),
        home_players=np.zeros((2, 1, 2)),
        away_players=np.ones((2, 1, 2)),
    )
    events = (MatchEvent(HOME, EventType.PASS, 1, 0, 1),)
    return Match(match_id, {1: tracking}, {1: np.arange(2, dtype=np.int64)}, events)


def assert_same(a: Match, b: Match) -> None:
    assert a.match_id == b.match_id
    assert a.events == b.events
    assert sorted(a.tracking) == sorted(b.tracking) == sorted(b.frames)
    for p in a.tracking:
        for name in ("timestamps", "ball", "home_players", "away_players"):
            x, y = getattr(a.tracking[p], name), getattr(b.tracking[p], name)
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)  # NaNs compare equal here
        np.testing.assert_array_equal(a.frames[p], b.frames[p])
        assert a.frames[p].dtype == b.frames[p].dtype


@pytest.fixture
def fake_dataset(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the registry with one dataset of two synthetic matches; records loads."""

    loads: list[str] = []

    def load(_: Path, match_id: str) -> Match:
        loads.append(match_id)
        return match(match_id)

    fake = Dataset("fake", "fake", lambda _: ["A", "B"], load)
    monkeypatch.setattr(prepare, "DATASETS", {"fake": fake})
    return loads


def test_prepare_corpus_writes_every_match(tmp_path: Path, fake_dataset: list[str]) -> None:
    seen: list[PrepareStep] = []

    steps = prepare_corpus(tmp_path / "raw", tmp_path / "out", ["fake"], on_step=seen.append)
    written = read_match(tmp_path / "out" / "fake" / "B")

    assert [(s.match_id, s.action) for s in steps] == [("A", "written"), ("B", "written")]
    assert seen == steps
    assert_same(written, match("B"))


def test_prepare_corpus_skips_prepared_matches(tmp_path: Path, fake_dataset: list[str]) -> None:
    prepare_corpus(tmp_path / "raw", tmp_path / "out", ["fake"])

    again = prepare_corpus(tmp_path / "raw", tmp_path / "out", ["fake"])

    assert [s.action for s in again] == ["skipped", "skipped"]
    assert fake_dataset == ["A", "B"]  # skipped matches are not loaded


def test_prepare_corpus_can_overwrite(tmp_path: Path, fake_dataset: list[str]) -> None:
    prepare_corpus(tmp_path / "raw", tmp_path / "out", ["fake"])

    prepare_corpus(tmp_path / "raw", tmp_path / "out", ["fake"], overwrite=True)

    assert fake_dataset == ["A", "B", "A", "B"]


def test_prepare_corpus_rejects_unknown_datasets(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown datasets"):
        prepare_corpus(tmp_path, tmp_path, ["skillcorner"])


def test_synthetic_play_is_prepared_only_when_asked_for(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown datasets"):
        prepare_corpus(tmp_path, tmp_path, ["grf"])


def test_corpus_datasets_are_not_prepared_as_synthetic_play(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown datasets"):
        prepare_corpus(tmp_path, tmp_path, ["metrica"], synthetic=True)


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
