import numpy as np
import pytest

from situation_corpus import Target, held_out_base_rate, targets
from soccer_situation_domain import NextAction, PossessionEnd, SituationOutcome

OUTCOMES = {
    ("A", "a1"): SituationOutcome(NextAction.PASS, PossessionEnd.SHOT, reaches_final_third=True),
    ("B", "b1"): SituationOutcome(NextAction.LOSS, None, reaches_final_third=False),
}


def test_targets_can_be_chosen_and_keep_their_order() -> None:
    chosen = targets(OUTCOMES, ["final_third", "next_action"])

    assert [t.name for t in chosen] == ["next_action", "final_third"]


def test_unknown_targets_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown targets"):
        targets(OUTCOMES, ["goal"])


def test_target_rejects_out_of_range_labels() -> None:
    with pytest.raises(ValueError, match="out of range"):
        Target(name="t", classes=("no", "yes"), labels={("A", "a1"): 2})


def test_held_out_base_rate_without_a_held_out_match_uses_every_match() -> None:
    labels = {
        ("A", "a1"): 1,
        ("A", "a2"): 1,
        ("B", "b1"): 0,
        ("B", "b2"): 0,
        ("C", "c1"): 0,
        ("C", "c2"): None,
    }
    target = Target(name="t", classes=("no", "yes"), labels=labels)

    without_a = held_out_base_rate(target, "A")
    every_match = held_out_base_rate(target, None)

    np.testing.assert_allclose(without_a, [4 / 5, 1 / 5])
    np.testing.assert_allclose(every_match, [4 / 7, 3 / 7])
