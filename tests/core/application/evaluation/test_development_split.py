from collections import Counter

import pytest

from evaluation import (
    DEVELOPMENT_MATCHES,
    EVALUATED_DATASETS,
    TEST_MATCHES,
    MatchSelection,
    half_split,
    selected_matches,
)
from situation_corpus import EvaluationCorpus

FIRST_DRAW = {
    "idsse": [f"DFL-MAT-J03W{code}" for code in ("MX", "N1", "OH", "OY", "PY", "QQ", "R9")],
    "metrica": ["Sample_Game_1", "Sample_Game_2"],
    "pff": [
        *("10505", "10510", "10512", "10513", "10515", "10517"),
        *("3813", "3815", "3816", "3817", "3818", "3819", "3821", "3823", "3824", "3828"),
        *("3829", "3831", "3832", "3834", "3836", "3837", "3838", "3839", "3841", "3842"),
        *("3845", "3849", "3854", "3858", "3859"),
    ],
    "soccertrack": [
        *("117092", "117093", "118575", "118576", "118577", "118578"),
        *("128057", "128058", "132831", "132877"),
    ],
}
ADDED_PFF = [
    *("10502", "10503", "10504", "10506", "10507", "10508", "10509", "10511", "10514", "10516"),
    *("3812", "3814", "3820", "3822", "3825", "3826", "3827", "3830", "3833", "3835", "3840"),
    *("3843", "3844", "3846", "3847", "3848", "3850", "3851", "3852", "3853", "3855", "3856"),
    "3857",
]


DATASET_OF = {
    match: dataset
    for dataset, matches in {**FIRST_DRAW, "pff": FIRST_DRAW["pff"] + ADDED_PFF}.items()
    for match in matches
}
SOCCERTRACK_MATCHES = set(FIRST_DRAW["soccertrack"])


def test_the_rule_reproduces_the_recorded_development_matches_without_soccertrack() -> None:
    every_match = set(DATASET_OF) - SOCCERTRACK_MATCHES

    development = half_split(FIRST_DRAW) | half_split({"pff": ADDED_PFF}, rounding="down")

    assert development - SOCCERTRACK_MATCHES == DEVELOPMENT_MATCHES
    assert every_match - development == TEST_MATCHES


def test_the_two_partitions_are_disjoint_and_cover_the_73_matches() -> None:
    every_match = DEVELOPMENT_MATCHES | TEST_MATCHES

    overlap = DEVELOPMENT_MATCHES & TEST_MATCHES

    assert not overlap
    assert (len(DEVELOPMENT_MATCHES), len(TEST_MATCHES), len(every_match)) == (37, 36, 73)
    assert not every_match & SOCCERTRACK_MATCHES


def test_every_evaluated_dataset_is_split_in_half() -> None:
    development = Counter(DATASET_OF[match] for match in DEVELOPMENT_MATCHES)

    test = Counter(DATASET_OF[match] for match in TEST_MATCHES)

    assert set(development) == set(test) == set(EVALUATED_DATASETS)
    assert all(abs(development[dataset] - test[dataset]) <= 1 for dataset in EVALUATED_DATASETS)


def corpus_of(matches: list[str]) -> EvaluationCorpus:
    return EvaluationCorpus(
        situations=(),
        outcomes={},
        teams={},
        datasets=dict.fromkeys(matches, "pff"),
        excluded_by_match={match: Counter() for match in matches},
    )


@pytest.mark.parametrize(
    ("selection", "kept"),
    [("all", {"10513", "10505"}), ("development", {"10513"}), ("test", {"10505"})],
)
def test_a_selection_keeps_its_matches(selection: MatchSelection, kept: set[str]) -> None:
    corpus = corpus_of(["10513", "10505"])  # one development match, one test match

    selected = selected_matches(corpus, selection)

    assert set(selected.datasets) == kept
