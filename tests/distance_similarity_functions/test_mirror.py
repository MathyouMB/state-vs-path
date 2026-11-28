from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import BallDTWDistance
from distance_similarity_functions.interaction import (
    InteractionAwareDistance,
    InteractionWeights,
)
from distance_similarity_functions.mirror import (
    mirrored_features,
    mirrored_situation,
    query_versions,
)
from distance_similarity_functions.multi_agent import (
    FEATURE_NAMES,
    MIRROR_COLUMNS,
    MultiAgentDistance,
)
from soccer_situation_domain.situation import Situation, situation_key
from soccer_situation_domain.tracking import TrackingSequence

FRAMES = 25
SITUATION_IDS = [f"s{i}" for i in range(6)]
MIRROR_IDS = [f"{sid}+mirror" for sid in SITUATION_IDS]
TEAMS = {("M", sid): "Home" for sid in SITUATION_IDS + MIRROR_IDS}

Distance = BallDTWDistance | MultiAgentDistance | InteractionAwareDistance
DISTANCES: dict[str, Callable[[bool], Distance]] = {
    "ball": lambda invariant: BallDTWDistance(window=3, mirror_invariant=invariant),
    "multi_agent": lambda invariant: MultiAgentDistance(
        TEAMS, window=3, mirror_invariant=invariant
    ),
    "interaction": lambda invariant: InteractionAwareDistance(
        TEAMS,
        window=3,
        interaction_weights=InteractionWeights(carrier_status=0.5),
        mirror_invariant=invariant,
    ),
}


def team(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-30, 30, (10, 2)) + np.cumsum(rng.normal(0, 0.3, (FRAMES, 10, 2)), 0)
    return np.concatenate([np.tile([keeper_x, 0.0], (FRAMES, 1, 1)), outfield], axis=1)


def team_situation(sid: str, seed: int) -> Situation:
    """A situation whose ball stays within a metre of one home player for most frames."""

    rng = np.random.default_rng(seed)
    home = team(rng, -48.0)
    carrier = home[:, 1]
    ball = carrier + rng.normal(0, 0.5, (FRAMES, 2))
    ball[FRAMES // 2 :] += np.linspace(0, 15, FRAMES - FRAMES // 2)[:, None]  # a pass away
    tracking = TrackingSequence(np.arange(FRAMES) * 0.04, ball, home, team(rng, 48.0))
    return Situation(sid, "M", 1, tracking)


def mirror_copy(situation: Situation) -> Situation:
    return replace(mirrored_situation(situation), id=f"{situation.id}+mirror")


SITUATIONS = [team_situation(sid, seed) for seed, sid in enumerate(SITUATION_IDS)]


def test_mirror_columns_are_the_y_coordinates() -> None:
    names = [FEATURE_NAMES[column] for column in MIRROR_COLUMNS]

    assert names == ["ball_y", "att_centroid_y", "def_centroid_y"]


def test_mirrored_features_negate_only_the_mirror_columns() -> None:
    features = np.arange(12, dtype=np.float64).reshape(3, 4)

    out = mirrored_features(features, (1, 3))

    np.testing.assert_array_equal(out[:, [0, 2]], features[:, [0, 2]])
    np.testing.assert_array_equal(out[:, [1, 3]], -features[:, [1, 3]])
    assert features[0, 1] == 1.0  # the input is not changed


def test_query_versions_without_mirror_columns_is_the_query_alone() -> None:
    features = np.ones((3, 2))

    versions = query_versions(features, ())

    assert len(versions) == 1
    assert versions[0] is features


@pytest.mark.parametrize("name", DISTANCES)
def test_a_mirrored_copy_is_at_distance_zero(name: str) -> None:
    distance = DISTANCES[name](True)
    original = SITUATIONS[0]
    copy = mirror_copy(original)

    pair = distance(original, copy)
    batch = distance.distances_to(original, [copy])

    assert pair == 0.0
    assert batch[0] == 0.0


@pytest.mark.parametrize("name", DISTANCES)
def test_without_mirror_invariance_a_mirrored_copy_is_not_at_distance_zero(name: str) -> None:
    distance = DISTANCES[name](False)
    original = SITUATIONS[0]

    value = distance(original, mirror_copy(original))

    assert value > 0.0


@pytest.mark.parametrize("name", DISTANCES)
def test_the_distance_is_the_smaller_of_the_query_and_its_mirror_image(name: str) -> None:
    invariant, plain = DISTANCES[name](True), DISTANCES[name](False)
    query, candidates = SITUATIONS[0], SITUATIONS[1:]
    expected = [min(plain(query, c), plain(mirror_copy(query), c)) for c in candidates]

    pairs = [invariant(query, c) for c in candidates]
    batch = invariant.distances_to(query, candidates)

    assert pairs == pytest.approx(expected, rel=1e-12)
    np.testing.assert_array_equal(batch, pairs)


@pytest.mark.parametrize("name", DISTANCES)
def test_mirroring_either_side_or_both_changes_nothing(name: str) -> None:
    distance = DISTANCES[name](True)
    a, b = SITUATIONS[0], SITUATIONS[1]

    values = [
        distance(a, b),
        distance(mirror_copy(a), b),
        distance(a, mirror_copy(b)),
        distance(mirror_copy(a), mirror_copy(b)),
        distance(b, a),
    ]

    assert values == pytest.approx([values[0]] * len(values), rel=1e-12)


@pytest.mark.parametrize("name", DISTANCES)
def test_the_lower_bounds_never_exceed_the_mirror_invariant_distance(name: str) -> None:
    distance = DISTANCES[name](True)
    query = SITUATIONS[0]
    candidates = SITUATIONS[1:] + [mirror_copy(s) for s in SITUATIONS[1:]]

    bounds = distance.lower_bounds_to(query, candidates)
    distances = distance.distances_to(query, candidates)

    assert (bounds <= distances).all()


@pytest.mark.parametrize("name", DISTANCES)
def test_the_lower_bounds_are_the_smaller_of_both_versions(name: str) -> None:
    invariant, plain = DISTANCES[name](True), DISTANCES[name](False)
    query, candidates = SITUATIONS[0], SITUATIONS[1:]
    expected = np.minimum(
        plain.lower_bounds_to(query, candidates),
        plain.lower_bounds_to(mirror_copy(query), candidates),
    )

    bounds = invariant.lower_bounds_to(query, candidates)

    np.testing.assert_array_equal(bounds, expected)


def test_situation_keys_are_unchanged_by_mirroring() -> None:
    original = SITUATIONS[0]

    mirrored = mirrored_situation(original)

    assert situation_key(mirrored) == situation_key(original)
    np.testing.assert_array_equal(mirrored.tracking.ball[:, 1], -original.tracking.ball[:, 1])
