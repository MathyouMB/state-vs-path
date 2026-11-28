from pathlib import Path

import pytest
from live_browser.live import LiveBrowser, NotReadyError, UnknownSituationError

from evaluation.precedent_search.live_match import PREFIX_FRAMES, LiveMatch, LiveQuery
from evaluation.precedent_search.serialise import result_dict


def test_before_indexing_playback_works(corpus_dir: Path) -> None:
    browser = LiveBrowser(corpus_dir, ["metrica"], threads=1)

    status = browser.status()
    listing = browser.corpus.listing()
    situations = browser.situations("metrica", "Sample_Game_1")

    assert status["ready"] is False and status["situations"] is None
    assert len(listing) == 3
    assert situations and all(s["in_corpus"] is None for s in situations)


def test_before_indexing_search_says_so(corpus_dir: Path) -> None:
    browser = LiveBrowser(corpus_dir, ["metrica"], threads=1)

    with pytest.raises(NotReadyError, match="still indexing"):
        browser.live("metrica", "Sample_Game_1", 1, 300)


def test_a_failed_index_is_reported(tmp_path: Path) -> None:
    browser = LiveBrowser(tmp_path, ["metrica"], threads=1)

    browser.index()  # nothing prepared there
    status = browser.status()

    assert status["ready"] is False and "FileNotFoundError" in status["error"]
    with pytest.raises(NotReadyError, match="FileNotFoundError"):
        browser.live("metrica", "Sample_Game_1", 1, 300)


def test_status_once_indexed(ready_browser: LiveBrowser) -> None:
    status = ready_browser.status()

    assert status["matches"] == 3 and status["situations"] > 10
    assert status["methods"] == ["ball", "multi_agent", "interaction"]
    assert status["prefix_frames"] == PREFIX_FRAMES


def test_situations_mark_the_possessions_in_the_corpus(ready_browser: LiveBrowser) -> None:
    situations = ready_browser.situations("metrica", "Sample_Game_2")
    inside = [s for s in situations if s["in_corpus"]]

    assert [s["start"] for s in situations] == sorted(s["start"] for s in situations)
    assert inside and all(s["outcome"]["next_action"] for s in inside)


def test_live_answers_as_the_shared_search_does(ready_browser: LiveBrowser) -> None:
    live = LiveMatch(ready_browser.corpus.load("metrica", "Sample_Game_2"))
    start = live.possessions(1)[2][0]
    query = live.query_at(1, start + 79)
    assert isinstance(query, LiveQuery)
    assert ready_browser.search is not None
    expected = [result_dict(r) for r in ready_browser.search.search(query, k=5)]

    answer = ready_browser.live("metrica", "Sample_Game_2", 1, start + 79, k=5)

    assert answer["query"]["searchable"] and answer["query"]["frames"] == 80
    assert len(answer["query_ball"]) == 80
    strip = [{k: v for k, v in r.items() if k != "ms"} for r in expected]
    assert [{k: v for k, v in r.items() if k != "ms"} for r in answer["results"]] == strip
    for result in answer["results"]:
        assert all(p["match_id"] != "Sample_Game_2" for p in result["precedents"])


def test_live_with_nothing_to_search(ready_browser: LiveBrowser) -> None:
    live = LiveMatch(ready_browser.corpus.load("metrica", "Sample_Game_1"))
    start, end, _ = live.possessions(1)[1]

    early = ready_browser.live("metrica", "Sample_Game_1", 1, start + 3)
    gap = ready_browser.live("metrica", "Sample_Game_1", 1, end + 2)

    assert not early["query"]["searchable"] and early["results"] == []
    assert "waiting" in early["query"]["reason"]
    assert gap["query"]["reason"].startswith("no possession")


def test_the_own_match_can_be_included(ready_browser: LiveBrowser) -> None:
    live = LiveMatch(ready_browser.corpus.load("metrica", "Sample_Game_3"))
    start = live.possessions(1)[1][0]

    answer = ready_browser.live(
        "metrica", "Sample_Game_3", 1, start + PREFIX_FRAMES, k=3, include_own_match=True
    )
    first = answer["results"][0]["precedents"][0]

    assert (first["match_id"], first["distance"]) == ("Sample_Game_3", 0.0)
    assert answer["actual"] == first["outcome"]


def test_a_situation_for_the_preview(ready_browser: LiveBrowser) -> None:
    answer = ready_browser.live("metrica", "Sample_Game_1", 1, 3 * 220 + 150)
    precedent = answer["results"][0]["precedents"][0]

    situation = ready_browser.situation(precedent["match_id"], precedent["id"])

    assert len(situation["frames"]) == PREFIX_FRAMES
    assert len(situation["frames"][0]) == 1 + situation["n_home"] + situation["n_away"]
    assert situation["start_row"] == precedent["start_row"]
    assert situation["team"] in ("Home", "Away")


def test_an_unknown_situation_is_an_error(ready_browser: LiveBrowser) -> None:
    with pytest.raises(UnknownSituationError):
        ready_browser.situation("Sample_Game_1", "nope")


def test_bad_k_is_rejected(ready_browser: LiveBrowser) -> None:
    with pytest.raises(ValueError, match="k must be"):
        ready_browser.live("metrica", "Sample_Game_1", 1, 300, k=0)
