import json
from pathlib import Path

import numpy as np
import pytest

from dataset_loaders import prepared
from dataset_loaders.prepared import (
    MATCH_FILE,
    PreparedMatchError,
    PrepareStep,
    is_prepared,
    list_prepared,
    prepare_corpus,
    read_match,
    write_match,
)
from dataset_loaders.sources.registry import DATASETS, SYNTHETIC_DATASETS, Dataset
from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import TrackingSequence

NAN = float("nan")


def tracking(n: int, start: float, n_home: int = 2, n_away: int = 3) -> TrackingSequence:
    rng = np.random.default_rng(int(start))
    ball = rng.normal(size=(n, 2))
    ball[1] = NAN  # an untracked ball
    home = rng.normal(size=(n, n_home, 2))
    home[2, 0] = NAN  # a player off the pitch
    return TrackingSequence(
        timestamps=start + 0.04 * np.arange(n, dtype=np.float64),
        ball=ball,
        home_players=home,
        away_players=rng.normal(size=(n, n_away, 2)),
    )


def match(match_id: str = "M1") -> Match:
    return Match(
        match_id=match_id,
        tracking={1: tracking(5, 0.0), 2: tracking(4, 100.0, n_home=3)},
        frames={1: np.arange(1, 6, dtype=np.int64), 2: np.arange(2501, 2505, dtype=np.int64)},
        events=(
            MatchEvent(HOME, EventType.SET_PIECE, 1, 1, None),
            MatchEvent(HOME, EventType.PASS, 1, 2, 4),
            MatchEvent(AWAY, EventType.BALL_LOST, 2, 2502, 2503),
        ),
    )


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


def test_a_written_match_reads_back_exactly(tmp_path: Path) -> None:
    original = match()

    folder = write_match(original, "metrica", tmp_path)
    read_back = read_match(folder)

    assert folder == tmp_path / "metrica" / "M1"
    assert_same(read_back, original)


def test_read_match_is_read_only_like_a_loaded_match(tmp_path: Path) -> None:
    loaded = read_match(write_match(match(), "metrica", tmp_path))

    assert not loaded.tracking[1].ball.flags.writeable
    assert not loaded.frames[2].flags.writeable


def test_match_json_is_readable(tmp_path: Path) -> None:
    meta = json.loads((write_match(match(), "pff", tmp_path) / MATCH_FILE).read_text())

    assert meta["dataset"] == "pff"
    assert meta["frame_rate_hz"] == 25
    assert meta["periods"] == [1, 2]
    assert meta["events"][1] == {
        "team": "Home",
        "type": "PASS",
        "period": 1,
        "start_frame": 2,
        "end_frame": 4,
    }


def test_a_folder_without_match_json_is_not_prepared(tmp_path: Path) -> None:
    folder = write_match(match(), "metrica", tmp_path)
    (folder / MATCH_FILE).unlink()

    still_prepared = is_prepared(tmp_path, "metrica", "M1")
    listing = list_prepared(tmp_path)

    assert not still_prepared
    assert listing == []
    with pytest.raises(PreparedMatchError, match=r"no match\.json"):
        read_match(folder)


def test_another_schema_version_is_rejected(tmp_path: Path) -> None:
    folder = write_match(match(), "metrica", tmp_path)
    meta = json.loads((folder / MATCH_FILE).read_text())
    meta["schema_version"] = 0
    (folder / MATCH_FILE).write_text(json.dumps(meta))

    with pytest.raises(PreparedMatchError, match="schema version"):
        read_match(folder)


def test_an_unknown_event_type_is_a_load_error(tmp_path: Path) -> None:
    folder = write_match(match(), "metrica", tmp_path)
    meta = json.loads((folder / MATCH_FILE).read_text())
    meta["events"][0]["type"] = "DRIBBLE"
    (folder / MATCH_FILE).write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="DRIBBLE"):
        read_match(folder)


def test_list_prepared_orders_by_dataset_then_match_and_filters(tmp_path: Path) -> None:
    for dataset, match_id in [("pff", "2"), ("idsse", "B"), ("pff", "1"), ("idsse", "A")]:
        write_match(match(match_id), dataset, tmp_path)

    everything = list_prepared(tmp_path)
    pff_only = list_prepared(tmp_path, ["pff"])
    missing = list_prepared(tmp_path / "missing")
    first_idsse = list_prepared(tmp_path, ["idsse"])[0].load()

    assert [(m.dataset, m.match_id) for m in everything] == [
        ("idsse", "A"),
        ("idsse", "B"),
        ("pff", "1"),
        ("pff", "2"),
    ]
    assert [m.match_id for m in pff_only] == ["1", "2"]
    assert missing == []
    assert_same(first_idsse, match("A"))


@pytest.fixture
def fake_dataset(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the registry with one dataset of two synthetic matches; records loads."""

    loads: list[str] = []

    def load(_: Path, match_id: str) -> Match:
        loads.append(match_id)
        return match(match_id)

    fake = Dataset("fake", "fake", lambda _: ["A", "B"], load)
    monkeypatch.setattr(prepared, "DATASETS", {"fake": fake})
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
