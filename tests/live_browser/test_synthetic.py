"""Synthetic play in the live browser: watched and searched from, never a precedent."""

from pathlib import Path

from live_browser.live import LiveBrowser

from precedent_search.live_match import PREFIX_FRAMES, LiveMatch


def test_synthetic_games_are_listed_but_not_indexed(synthetic_browser: LiveBrowser) -> None:
    listing = synthetic_browser.corpus.listing()
    status = synthetic_browser.status()

    assert {"dataset": "grf", "match_id": "grf-0000"} in listing
    assert status["synthetic_datasets"] == ["grf"]
    assert status["datasets"] == ["metrica"]
    assert status["matches"] == 3


def test_a_synthetic_game_is_searched_against_the_corpus(synthetic_browser: LiveBrowser) -> None:
    live = LiveMatch(synthetic_browser.corpus.load("grf", "grf-0000"))
    start = live.possessions(1)[1][0]

    answer = synthetic_browser.live("grf", "grf-0000", 1, start + PREFIX_FRAMES - 1, k=5)

    precedents = [p for result in answer["results"] for p in result["precedents"]]
    methods = [result["method"] for result in answer["results"]]
    assert answer["query"]["searchable"] and methods == synthetic_browser.methods
    assert precedents and all(p["dataset"] == "metrica" for p in precedents)
    assert answer["actual"] is not None


def test_a_synthetic_games_possessions_are_labelled_before_indexing(
    corpus_dir: Path, synthetic_dir: Path
) -> None:
    browser = LiveBrowser(corpus_dir, threads=1, synthetic_dir=synthetic_dir)

    situations = browser.situations("grf", "grf-0000")

    assert all(s["in_corpus"] is not None for s in situations)
    assert any(s["in_corpus"] and s["outcome"]["possession_end"] for s in situations)
