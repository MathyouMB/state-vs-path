from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from dataset_loaders import DATASETS, METRICA_GAMES
from prepared_corpus import PreparedCorpus, write_match
from situation_corpus import CORPUS_DATASETS, build_corpus, load_corpus, targets
from situation_corpus.corpus import ENDED_INSIDE_WINDOW
from soccer_situation_domain import (
    AWAY,
    FRAME_SECONDS,
    HOME,
    EventType,
    Match,
    MatchEvent,
    NextAction,
    TrackingSequence,
    situation_key,
)

RAW = Path(__file__).resolve().parents[4] / "data" / "raw"
needs_metrica = pytest.mark.skipif(
    not DATASETS["metrica"].raw_dir(RAW).is_dir(), reason="Metrica raw data not downloaded"
)


POSSESSION_SECONDS = (4, 6, 10)


def frames_in(seconds: float) -> int:
    return round(seconds / FRAME_SECONDS)


def match_of_three_possessions() -> Match:
    """Possessions of ``POSSESSION_SECONDS``, each with a pass after 3.5 s, then a loss in its
    last 0.2 s."""

    total = frames_in(sum(POSSESSION_SECONDS))
    events = []
    start = 0
    for seconds, team in zip(POSSESSION_SECONDS, (HOME, AWAY, HOME), strict=True):
        end = start + frames_in(seconds) - 1
        passed = start + frames_in(3.5)
        events += [
            MatchEvent(team, EventType.RECOVERY, 1, start, None),
            MatchEvent(team, EventType.PASS, 1, passed, passed + 1),
            MatchEvent(team, EventType.BALL_LOST, 1, end - frames_in(0.2), end),
        ]
        start = end + 1
    players = np.random.default_rng(0).uniform(-30, 30, (2, 11, 2))
    players[:, 0] = [[-50, 0], [50, 0]]  # the goalkeepers
    home, away = np.repeat(players[:, None], total, axis=1)
    tracking = TrackingSequence(
        np.arange(total) * FRAME_SECONDS, np.zeros((total, 2)), home_players=home, away_players=away
    )
    return Match("M", {1: tracking}, {1: np.arange(total)}, tuple(events))


@pytest.mark.parametrize(("seconds", "situations"), [(3.0, 3), (5.0, 2), (8.0, 1)])
def test_the_situation_length_sets_the_window_and_which_possessions_are_long_enough(
    tmp_path: Path, seconds: float, situations: int
) -> None:
    write_match(match_of_three_possessions(), "metrica", tmp_path)

    corpus = load_corpus(PreparedCorpus(tmp_path), ["metrica"], seconds)

    lengths = [len(situation.tracking.timestamps) for situation in corpus.situations]
    assert lengths == [frames_in(seconds)] * situations
    assert corpus.excluded["rejected by extraction: too_short"] == 3 - situations


def test_outcomes_are_read_after_the_chosen_length() -> None:
    matches = [("metrica", match_of_three_possessions())]

    before_the_pass = build_corpus(matches, situation_seconds=3.0)
    after_the_pass = build_corpus(matches, situation_seconds=5.0)

    assert {o.next_action for o in before_the_pass.outcomes.values()} == {NextAction.PASS}
    assert {o.next_action for o in after_the_pass.outcomes.values()} == {NextAction.LOSS}


def test_without_dataset_drops_its_matches_everywhere() -> None:
    match = match_of_three_possessions()
    datasets = {"A": "metrica", "B": "soccertrack", "C": "idsse"}
    full = build_corpus([(name, replace(match, match_id=m)) for m, name in datasets.items()])

    without = full.without_dataset("soccertrack")

    assert without.matches == ["A", "C"]
    assert {m for m, _ in without.outcomes} == {m for m, _ in without.teams} == {"A", "C"}
    assert set(without.datasets) == set(without.excluded_by_match) == {"A", "C"}
    assert without.excluded == Counter({"rejected by extraction: too_short": 2})


def test_only_matches_keeps_those_matches_in_corpus_order() -> None:
    match = match_of_three_possessions()
    full = build_corpus([("metrica", replace(match, match_id=m)) for m in ("A", "B", "C")])

    kept = full.only_matches(["C", "A"])

    assert kept.matches == ["A", "C"]
    assert [situation.match_id for situation in kept.situations] == ["A", "A", "C", "C"]
    assert {m for m, _ in kept.outcomes} == {m for m, _ in kept.teams} == {"A", "C"}
    assert set(kept.datasets) == set(kept.excluded_by_match) == {"A", "C"}


def metrica_matches() -> list[tuple[str, Match]]:
    return [("metrica", DATASETS["metrica"].load_match(RAW, g)) for g in METRICA_GAMES]


@needs_metrica
def test_corpus_is_labelled_complete_and_accounts_for_every_exclusion() -> None:
    corpus = build_corpus(metrica_matches())
    keys = [situation_key(s) for s in corpus.situations]

    assert len(keys) == len(set(keys)) > 200
    assert set(corpus.outcomes) == set(corpus.teams) == set(keys)
    assert corpus.matches == list(METRICA_GAMES)
    assert corpus.datasets == dict.fromkeys(METRICA_GAMES, "metrica")
    assert corpus.excluded[ENDED_INSIDE_WINDOW] > 0
    assert set(corpus.excluded_by_match) == set(METRICA_GAMES)
    for target in targets(corpus.outcomes):
        seen = {v for v in target.labels.values() if v is not None}
        assert len(seen) >= 2, target.name  # every target has real variation


@needs_metrica
def test_the_prepared_corpus_gives_the_same_evaluation_corpus(tmp_path: Path) -> None:
    from_raw = build_corpus(metrica_matches())
    for dataset, match in metrica_matches():
        write_match(match, dataset, tmp_path)

    from_prepared = load_corpus(PreparedCorpus(tmp_path), ["metrica"])

    assert [situation_key(s) for s in from_prepared.situations] == [
        situation_key(s) for s in from_raw.situations
    ]
    assert from_prepared.outcomes == from_raw.outcomes
    assert from_prepared.teams == from_raw.teams
    assert from_prepared.excluded == from_raw.excluded


@needs_metrica
def test_a_match_id_seen_twice_is_an_error() -> None:
    match = metrica_matches()[0][1]

    with pytest.raises(ValueError, match="appears twice"):
        build_corpus([("metrica", match), ("idsse", match)])


def test_a_dataset_that_was_not_prepared_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="stratalign prepare --datasets pff"):
        load_corpus(PreparedCorpus(tmp_path), ["pff"])


def test_the_corpus_datasets_are_the_ones_with_a_loader() -> None:
    with_a_loader = list(DATASETS)

    assert with_a_loader == list(CORPUS_DATASETS)
