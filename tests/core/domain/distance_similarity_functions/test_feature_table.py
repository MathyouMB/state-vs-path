import numpy as np
import pytest

from distance_similarity_functions import (
    NAMED_SPECS,
    FeatureTable,
    distance_from_spec,
    feature_table,
)
from soccer_situation_domain import Situation, TrackingSequence

FRAMES = 12


def ball_situation(sid: str, shift: float) -> Situation:
    ball = np.column_stack([np.linspace(0, 10, FRAMES) + shift, np.linspace(0, 3, FRAMES)])
    empty = np.zeros((FRAMES, 1, 2))
    seq = TrackingSequence(np.arange(FRAMES, dtype=np.float64) * 0.04, ball, empty, empty)
    return Situation(sid, "M", 1, seq)


TABLE = FeatureTable(
    ("a", "b", "c"),
    {("M", "1"): np.arange(12.0).reshape(4, 3), ("M", "2"): np.ones((4, 3))},
)


def test_a_table_selects_columns_and_last_frames() -> None:
    selected = TABLE.select(["c", "a"]).last(2)

    assert selected.names == ("c", "a")
    np.testing.assert_array_equal(selected.values[("M", "1")], [[8.0, 6.0], [11.0, 9.0]])


def test_a_table_names_what_it_lacks() -> None:
    with pytest.raises(KeyError, match="no columns \\['d'\\]"):
        TABLE.select(["d"])
    with pytest.raises(KeyError, match="no situation"):
        TABLE.raw(("M", "3"), ["a"])


def test_a_distance_reading_the_table_equals_one_computing_its_features() -> None:
    spec = NAMED_SPECS["ball"]
    situations = [ball_situation("1", 0.0), ball_situation("2", 4.0)]

    table = feature_table(spec, situations)
    computed = distance_from_spec(spec, cache=True)
    shared = distance_from_spec(spec, cache=True, table=table)

    assert table.names == ("ball_x", "ball_y")
    assert shared(*situations) == computed(*situations)


def test_an_end_state_reads_no_table() -> None:
    with pytest.raises(ValueError, match="reads no feature table"):
        distance_from_spec(NAMED_SPECS["end_state"], {}, table=TABLE)
