"""Attacking-direction normalisation: the team in possession always attacks toward +x.

Coordinates are centre-origin metres. A direction is +1 (attacking toward +x) or -1 (toward
-x). A team attacking -1 is rotated 180° about the centre spot, (x, y) -> (-x, -y); further
ball columns, such as height, are unchanged, and +1 is the identity. Missing (NaN) coordinates
stay missing, and inputs are never modified.

In each period a team attacks away from its goalkeeper: the player whose mean x is furthest
from the centre line, among those on the pitch for at least MIN_PRESENCE of the period. Why a
half-turn, and how a contradiction between the two teams is settled:
``docs/methods/attacking_direction.md``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from segmentation.situations import SituationWindow
from soccer_situation_domain.match import AWAY, HOME
from soccer_situation_domain.tracking import TrackingSequence

MIN_GOALKEEPER_DEPTH_M = 25.0  # goalkeeper mean |x| must exceed this to count as evidence
MIN_PRESENCE = 0.5  # fraction of a period's frames a goalkeeper candidate must be on the pitch
CLEAR_GOALKEEPER_DEPTH_M = 40.0  # a keeper this deep (inside his own box on average) is decisive

AttackingDirections = dict[tuple[int, str], int]  # (period, team) -> +1 | -1


class AmbiguousAttackingDirectionError(ValueError):
    """Tracking does not clearly establish which way a team attacks."""


def _goalkeeper_mean_x(players: NDArray[np.float64]) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (unused squad slots)
        mean_x = np.nanmean(players[..., 0], axis=0)
    presence = (~np.isnan(players[..., 0])).mean(axis=0)
    mean_x[presence < MIN_PRESENCE] = np.nan
    if np.isnan(mean_x).all():
        raise AmbiguousAttackingDirectionError(
            f"no player on the pitch for at least {MIN_PRESENCE:.0%} of the period"
        )
    return float(mean_x[np.nanargmax(np.abs(mean_x))])


def infer_period_directions(tracking: TrackingSequence) -> dict[str, int]:
    """{"Home": ±1, "Away": ±1} for one period, from goalkeeper positions."""

    keeper_mean_x = {
        HOME: _goalkeeper_mean_x(tracking.home_players),
        AWAY: _goalkeeper_mean_x(tracking.away_players),
    }
    for team, x in keeper_mean_x.items():
        if abs(x) < MIN_GOALKEEPER_DEPTH_M:
            raise AmbiguousAttackingDirectionError(
                f"{team} goalkeeper mean x {x:+.1f} m is too close to the centre line"
            )
    directions = {team: -int(np.sign(x)) for team, x in keeper_mean_x.items()}
    if directions[HOME] == directions[AWAY]:
        clear = [team for team, x in keeper_mean_x.items() if abs(x) >= CLEAR_GOALKEEPER_DEPTH_M]
        if len(clear) != 1:
            raise AmbiguousAttackingDirectionError(
                f"both teams appear to attack {directions[HOME]:+d}x"
            )
        # One team's keeper is unmistakable; the other "keeper" was an outfield player
        # camped in the opponents' half. The teams attack opposite ways.
        decisive = clear[0]
        other = AWAY if decisive == HOME else HOME
        directions[other] = -directions[decisive]
    return directions


def infer_attacking_directions(tracking: Mapping[int, TrackingSequence]) -> AttackingDirections:
    """Directions for every (period, team) in a match's per-period tracking."""

    return {
        (period, team): direction
        for period, period_tracking in tracking.items()
        for team, direction in infer_period_directions(period_tracking).items()
    }


def _rotate_xy(array: NDArray[np.float64], direction: int) -> NDArray[np.float64]:
    rotated = np.array(array, dtype=np.float64, copy=True)
    if direction == -1:
        rotated[..., 0] *= -1
        rotated[..., 1] *= -1
    return rotated


def orient_tracking(tracking: TrackingSequence, direction: int) -> TrackingSequence:
    """New TrackingSequence rotated so a team attacking `direction` attacks toward +x."""

    if direction not in (1, -1):
        raise ValueError(f"direction must be +1 or -1, got {direction!r}")
    return TrackingSequence(
        timestamps=np.array(tracking.timestamps, copy=True),
        ball=_rotate_xy(tracking.ball, direction),
        home_players=_rotate_xy(tracking.home_players, direction),
        away_players=_rotate_xy(tracking.away_players, direction),
    )


def normalize_window(window: SituationWindow, directions: AttackingDirections) -> SituationWindow:
    """Situation and continuation oriented so the possessing team attacks toward +x.

    The returned window's ``segment`` still refers to the original, unrotated
    possession; only ``situation.tracking`` and ``continuation`` are transformed.
    """

    possession = window.segment.possession
    key = (possession.period, possession.team_id)
    if key not in directions:
        raise KeyError(
            f"no attacking direction for period {possession.period}, team {possession.team_id!r}"
        )
    direction = directions[key]
    return replace(
        window,
        situation=replace(
            window.situation, tracking=orient_tracking(window.situation.tracking, direction)
        ),
        continuation=orient_tracking(window.continuation, direction),
    )
