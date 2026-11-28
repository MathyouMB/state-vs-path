from pathlib import Path

import pytest

from dataset_loaders.prepared import write_match
from dataset_loaders.sources.registry import DATASETS, METRICA_GAMES
from evaluation.corpus import ENDED_INSIDE_WINDOW, build_corpus, load_corpus
from evaluation.targets import targets
from soccer_situation_domain.match import Match
from soccer_situation_domain.situation import situation_key

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
needs_metrica = pytest.mark.skipif(
    not DATASETS["metrica"].raw_dir(RAW).is_dir(), reason="Metrica raw data not downloaded"
)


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

    from_prepared = load_corpus(tmp_path, ["metrica"])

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
        load_corpus(tmp_path, ["pff"])
