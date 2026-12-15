"""The development and test matches (docs/decisions.md, D6, D39 and D57).

Design work and model selection use the development matches only; the test matches are
reserved. ``half_split`` is the rule that drew both lists, and the tests check that it
reproduces them. SoccerTrack's matches were drawn too, and are left out of both (D57).
``selected_matches`` cuts an evaluation corpus to either (``--matches``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from situation_corpus import EvaluationCorpus

SPLIT_SEED = 2026

EVALUATED_DATASETS = ("metrica", "idsse", "pff")  # the corpus's datasets without SoccerTrack (D57)

MatchSelection = Literal["all", "development", "test"]
MATCH_SELECTIONS: tuple[MatchSelection, ...] = ("all", "development", "test")

DEVELOPMENT_MATCHES = frozenset(
    {
        # The first draw, over the 50 matches of 2026-11-29, without SoccerTrack's (D57).
        "Sample_Game_2",
        "DFL-MAT-J03WMX",
        "DFL-MAT-J03WN1",
        "DFL-MAT-J03WOY",
        "DFL-MAT-J03WQQ",
        "10513",
        "10517",
        "3813",
        "3815",
        "3817",
        "3818",
        "3819",
        "3821",
        "3829",
        "3834",
        "3836",
        "3841",
        "3842",
        "3845",
        "3849",
        "3858",
        # The second draw, over the 33 PFF matches D36 added.
        "10503",
        "10506",
        "10509",
        "10516",
        "3814",
        "3820",
        "3827",
        "3840",
        "3843",
        "3844",
        "3846",
        "3848",
        "3851",
        "3852",
        "3853",
        "3857",
    }
)

TEST_MATCHES = frozenset(
    {
        "Sample_Game_1",
        "DFL-MAT-J03WOH",
        "DFL-MAT-J03WPY",
        "DFL-MAT-J03WR9",
        "10505",
        "10510",
        "10512",
        "10515",
        "3816",
        "3823",
        "3824",
        "3828",
        "3831",
        "3832",
        "3837",
        "3838",
        "3839",
        "3854",
        "3859",
        "10502",
        "10504",
        "10507",
        "10508",
        "10511",
        "10514",
        "3812",
        "3822",
        "3825",
        "3826",
        "3830",
        "3833",
        "3835",
        "3847",
        "3850",
        "3855",
        "3856",
    }
)


def half_split(
    match_ids_by_dataset: Mapping[str, Sequence[str]],
    seed: int = SPLIT_SEED,
    rounding: Literal["up", "down"] = "up",
) -> frozenset[str]:
    """The development half of the matches: one generator seeded with ``seed`` shuffles each
    dataset's sorted match ids in turn, datasets in the given order, and the first half of each,
    rounded as ``rounding`` says, is development. The first draw rounded up and the second,
    of the 33 added PFF matches, down (16 of them)."""

    generator = np.random.default_rng(seed)
    development: set[str] = set()
    for match_ids in match_ids_by_dataset.values():
        shuffled = generator.permutation(sorted(match_ids))
        half = -(-len(shuffled) // 2) if rounding == "up" else len(shuffled) // 2
        development.update(str(match_id) for match_id in shuffled[:half])

    return frozenset(development)


def selected_matches(corpus: EvaluationCorpus, selection: MatchSelection) -> EvaluationCorpus:
    """The corpus cut to the development or the test matches, or the whole of it for "all"."""

    if selection == "all":
        return corpus

    chosen, other = (
        (DEVELOPMENT_MATCHES, TEST_MATCHES)
        if selection == "development"
        else (TEST_MATCHES, DEVELOPMENT_MATCHES)
    )
    selected = corpus.only_matches(chosen)
    if set(selected.matches) & other:
        raise RuntimeError(f"a match outside the {selection} matches was selected")

    return selected
