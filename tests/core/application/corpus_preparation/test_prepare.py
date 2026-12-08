from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from corpus_preparation import PrepareStep, prepare_corpus
from prepared_corpus import PreparedCorpus, read_match
from soccer_situation_domain import HOME, EventType, Match, MatchEvent, TrackingSequence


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


@dataclass(frozen=True)
class FakeSource:
    """A dataset of two matches that records which of them were loaded."""

    dataset: str = "fake"
    loaded: list[str] = field(default_factory=list)

    def list_matches(self) -> list[str]:
        return ["A", "B"]

    def load_match(self, match_id: str) -> Match:
        self.loaded.append(match_id)
        return match(match_id)


def test_prepare_corpus_writes_every_match(tmp_path: Path) -> None:
    seen: list[PrepareStep] = []

    steps = prepare_corpus([FakeSource()], PreparedCorpus(tmp_path), on_step=seen.append)
    written = read_match(tmp_path / "fake" / "B")

    assert [(s.match_id, s.action) for s in steps] == [("A", "written"), ("B", "written")]
    assert seen == steps
    assert_same(written, match("B"))


def test_prepare_corpus_skips_prepared_matches(tmp_path: Path) -> None:
    source = FakeSource()
    prepare_corpus([source], PreparedCorpus(tmp_path))

    again = prepare_corpus([source], PreparedCorpus(tmp_path))

    assert [s.action for s in again] == ["skipped", "skipped"]
    assert source.loaded == ["A", "B"]  # skipped matches are not loaded


def test_prepare_corpus_can_overwrite(tmp_path: Path) -> None:
    source = FakeSource()
    prepare_corpus([source], PreparedCorpus(tmp_path))

    prepare_corpus([source], PreparedCorpus(tmp_path), overwrite=True)

    assert source.loaded == ["A", "B", "A", "B"]
