from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from live_browser.playback import (
    CHUNK_DTYPE,
    MAX_CHUNK_FRAMES,
    Corpus,
    UnknownMatchError,
    match_overview,
    tracking_chunk,
)

from dataset_loaders.prepared import write_match
from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent


def test_overview_converts_frame_numbers_to_rows(sample_match: Match) -> None:
    overview = match_overview(sample_match, "metrica")

    assert overview["dataset"] == "metrica"
    assert overview["frame_rate_hz"] == 25
    assert overview["periods"] == [
        {
            "period": 1,
            "n_frames": 10,
            "n_home": 2,
            "n_away": 3,
            "first_timestamp": 400.0,
            "ball_tracked": 0.9,
        }
    ]
    assert [(e["type"], e["start"], e["end"]) for e in overview["events"]] == [
        ("SET PIECE", 0, None),
        ("PASS", 1, 3),
        ("BALL LOST", 4, None),
        ("RECOVERY", 5, None),
        ("SHOT", 7, 8),
    ]


def test_overview_includes_possessions_in_rows(sample_match: Match) -> None:
    possessions = match_overview(sample_match, "metrica")["possessions"]

    assert [(p["team"], p["start"], p["end"]) for p in possessions] == [
        (HOME, 0, 4),
        (AWAY, 5, 8),  # ends with the shot (frame 109)
    ]
    assert possessions[0]["start_reason"] == "SET PIECE"


def test_event_frames_outside_the_tracking_are_clipped_to_the_period(sample_match: Match) -> None:
    match = sample_match
    late = MatchEvent(AWAY, EventType.BALL_OUT, 1, 500, None)
    early = MatchEvent(HOME, EventType.SET_PIECE, 1, 3, None)
    match = Match(match.match_id, match.tracking, match.frames, (early, late))

    rows = [e["start"] for e in match_overview(match, "pff")["events"]]

    assert rows == [0, 9]


def test_chunk_stacks_ball_home_away_as_float32_and_keeps_nan(sample_match: Match) -> None:
    match = sample_match
    seq = match.tracking[1]

    raw = tracking_chunk(match, 1, 3, 4)
    data = np.frombuffer(raw, dtype=CHUNK_DTYPE).reshape(4, 1 + 2 + 3, 2)

    np.testing.assert_array_equal(data[:, 0], seq.ball[3:7].astype(np.float32))
    np.testing.assert_array_equal(data[:, 1:3], seq.home_players[3:7].astype(np.float32))
    np.testing.assert_array_equal(data[:, 3:], seq.away_players[3:7].astype(np.float32))
    assert np.isnan(data[1, 0]).all()  # row 4: ball not tracked


def test_the_last_chunk_is_clipped_to_the_period(sample_match: Match) -> None:
    raw = tracking_chunk(sample_match, 1, 8, 750)
    past_the_end = tracking_chunk(sample_match, 1, 20, 750)

    assert len(raw) == 2 * 6 * 2 * CHUNK_DTYPE.itemsize
    assert past_the_end == b""


@pytest.mark.parametrize(("start", "count"), [(-1, 10), (0, 0), (0, MAX_CHUNK_FRAMES + 1)])
def test_bad_slices_are_rejected(sample_match: Match, start: int, count: int) -> None:
    with pytest.raises(ValueError, match="bad slice"):
        tracking_chunk(sample_match, 1, start, count)


def test_an_unknown_period_is_an_unknown_match_error(sample_match: Match) -> None:
    with pytest.raises(UnknownMatchError):
        tracking_chunk(sample_match, 3, 0, 10)


def test_corpus_lists_and_loads_prepared_matches(sample_match: Match, tmp_path: Path) -> None:
    write_match(replace(sample_match, match_id="B"), "pff", tmp_path)
    write_match(replace(sample_match, match_id="A"), "metrica", tmp_path)
    corpus = Corpus(tmp_path)

    listing = corpus.listing()
    overview = corpus.overview("pff", "B")

    assert listing == [
        {"dataset": "metrica", "match_id": "A"},
        {"dataset": "pff", "match_id": "B"},
    ]
    assert overview["match_id"] == "B"


def test_corpus_only_reaches_listed_matches(sample_match: Match, tmp_path: Path) -> None:
    write_match(replace(sample_match, match_id="A"), "metrica", tmp_path)
    corpus = Corpus(tmp_path)

    for dataset, match_id in [("metrica", "B"), ("pff", "A"), ("metrica", "../metrica/A")]:
        with pytest.raises(UnknownMatchError):
            corpus.load(dataset, match_id)


def test_corpus_keeps_only_the_most_recent_matches(sample_match: Match, tmp_path: Path) -> None:
    for name in "ABC":
        write_match(replace(sample_match, match_id=name), "metrica", tmp_path)
    corpus = Corpus(tmp_path, cache_size=2)

    first = corpus.load("metrica", "A")
    cached = corpus.load("metrica", "A")
    corpus.load("metrica", "B")
    corpus.load("metrica", "C")  # evicts A
    reloaded = corpus.load("metrica", "A")

    assert cached is first
    assert reloaded is not first
