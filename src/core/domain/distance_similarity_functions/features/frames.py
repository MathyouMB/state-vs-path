"""One situation's tracking as the features read it: who is on the pitch, the outfield players,
the ball carrier, and the other steps several features share, each computed once."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.ball_dtw import MissingBallObservationError
from soccer_situation_domain import AWAY, FRAME_SECONDS, HOME, TrackingSequence

MIN_PLAYERS_PER_TEAM = 7
DEFAULT_MAX_CARRIER_DISTANCE_M = 2.0
DEFAULT_VELOCITY_LAG_FRAMES = round(0.2 / FRAME_SECONDS)


class MissingPlayerObservationError(ValueError):
    """Player tracking is below the minimum completeness in docs/methods/multi_agent.md."""


def observed_players(players: NDArray[np.float64], team: str) -> NDArray[np.float64]:
    """(T, P_on, 2): the slots observed in every frame; rejects partly observed slots."""

    positions = np.asarray(players, dtype=np.float64)[..., :2]
    observed = ~np.isnan(positions).any(axis=-1)  # (T, P)
    full, never = observed.all(axis=0), ~observed.any(axis=0)
    if not (full | never).all():
        raise MissingPlayerObservationError(
            f"{team}: {int((~(full | never)).sum())} player slot(s) observed in only some frames"
        )
    if full.sum() < MIN_PLAYERS_PER_TEAM:
        raise MissingPlayerObservationError(
            f"{team}: {int(full.sum())} observed players, need >= {MIN_PLAYERS_PER_TEAM}"
        )

    return positions[:, full]


def observed_teams(
    tracking: TrackingSequence, possessing_team: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The attackers' and the defenders' ``observed_players``: the possessing team's, then the
    other team's."""

    home = observed_players(tracking.home_players, HOME)
    away = observed_players(tracking.away_players, AWAY)
    return (home, away) if possessing_team == HOME else (away, home)


def outfield(players: NDArray[np.float64], keeper_at_max_x: bool) -> NDArray[np.float64]:
    """The players without the keeper: the one whose mean x is largest or smallest."""

    mean_x = players[..., 0].mean(axis=0)
    keeper = int(np.argmax(mean_x) if keeper_at_max_x else np.argmin(mean_x))
    return np.delete(players, keeper, axis=1)


def backward_velocity(
    positions: NDArray[np.float64], times: NDArray[np.float64], lag: int
) -> NDArray[np.float64]:
    """(T - lag, ...) velocity at frames lag..T-1, from each frame and the one ``lag`` before."""

    elapsed = times[lag:] - times[:-lag]
    if not (elapsed > 0).all():
        raise ValueError("timestamps must increase")

    per_frame = elapsed.reshape((len(elapsed),) + (1,) * (positions.ndim - 1))
    velocity: NDArray[np.float64] = (positions[lag:] - positions[:-lag]) / per_frame
    return velocity


def validated_frames(
    tracking: TrackingSequence,
    possessing_team: str,
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
) -> Frames:
    """``Frames`` of `tracking`, once the possessing team and the ball are checked: a
    ``ValueError`` for an unknown team or no ball positions, a
    ``MissingBallObservationError`` for a missing one."""

    if possessing_team not in (HOME, AWAY):
        raise ValueError(f"possessing_team must be {HOME!r} or {AWAY!r}, got {possessing_team!r}")

    ball = np.asarray(tracking.ball, dtype=np.float64)
    if ball.ndim != 2 or ball.shape[1] < 2 or len(ball) == 0:
        raise ValueError(f"expected non-empty (T, 2+) ball positions, got {ball.shape}")

    if np.isnan(ball[:, :2]).any():
        raise MissingBallObservationError(
            f"{int(np.isnan(ball[:, :2]).any(axis=1).sum())} frame(s) have missing ball positions"
        )

    return Frames(tracking, possessing_team, max_carrier_distance, velocity_lag_frames)


@dataclass(frozen=True)
class Frames:
    """A situation's tracking, in canonical coordinates (the possessing team attacks +x).

    ``max_carrier_distance`` is how near the ball the nearest attacker must be to carry it;
    ``velocity_lag_frames`` is the lag of every backward-difference velocity.
    """

    tracking: TrackingSequence
    possessing_team: str
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES

    @cached_property
    def times(self) -> NDArray[np.float64]:
        return np.asarray(self.tracking.timestamps, dtype=np.float64)

    @cached_property
    def ball(self) -> NDArray[np.float64]:
        """(T, 2)."""

        return np.asarray(self.tracking.ball, dtype=np.float64)[:, :2]

    @cached_property
    def teams(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return observed_teams(self.tracking, self.possessing_team)

    @property
    def attackers(self) -> NDArray[np.float64]:
        """(T, A, 2): the possessing team's observed players, keeper included."""

        return self.teams[0]

    @property
    def defenders(self) -> NDArray[np.float64]:
        """(T, D, 2): the other team's observed players, keeper included."""

        return self.teams[1]

    @cached_property
    def attacking_outfield(self) -> NDArray[np.float64]:
        """The attackers without their keeper, who defends the -x goal."""

        return outfield(self.attackers, keeper_at_max_x=False)

    @cached_property
    def defending_outfield(self) -> NDArray[np.float64]:
        """The defenders without their keeper, who defends the +x goal."""

        return outfield(self.defenders, keeper_at_max_x=True)

    @cached_property
    def attacking_centroid(self) -> NDArray[np.float64]:
        """(T, 2): the mean position of the attacking outfield players."""

        centroid: NDArray[np.float64] = self.attacking_outfield.mean(axis=1)
        return centroid

    @cached_property
    def defending_centroid(self) -> NDArray[np.float64]:
        """(T, 2): the mean position of the defending outfield players."""

        centroid: NDArray[np.float64] = self.defending_outfield.mean(axis=1)
        return centroid

    @cached_property
    def ball_velocity(self) -> NDArray[np.float64]:
        """(T, 2), NaN in the first ``velocity_lag_frames`` frames."""

        return self.lagged_velocity(self.ball)

    @cached_property
    def attacking_centroid_velocity(self) -> NDArray[np.float64]:
        return self.lagged_velocity(self.attacking_centroid)

    @cached_property
    def defending_centroid_velocity(self) -> NDArray[np.float64]:
        return self.lagged_velocity(self.defending_centroid)

    def lagged_velocity(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        """``backward_velocity`` of `positions` at every frame, NaN before the lag."""

        velocity = np.full(positions.shape, np.nan)
        velocity[self.velocity_lag_frames :] = backward_velocity(
            positions, self.times, self.velocity_lag_frames
        )
        return velocity

    @cached_property
    def defender_distances(self) -> NDArray[np.float64]:
        """(T, D): each defender's distance to the ball."""

        distances: NDArray[np.float64] = np.linalg.norm(
            self.defenders - self.ball[:, None], axis=-1
        )
        return distances

    @cached_property
    def attacker_distances(self) -> NDArray[np.float64]:
        """(T, A): each attacker's distance to the ball."""

        distances: NDArray[np.float64] = np.linalg.norm(
            self.attackers - self.ball[:, None], axis=-1
        )
        return distances

    @cached_property
    def carrier_distance(self) -> NDArray[np.float64]:
        """(T,): the ball's distance to the nearest attacker."""

        nearest_attacker = self.attacker_distances.argmin(axis=1)
        distance: NDArray[np.float64] = self.attacker_distances[
            np.arange(len(self.ball)), nearest_attacker
        ]
        return distance

    @cached_property
    def carrier(self) -> NDArray[np.intp]:
        """(T,): the ball carrier, the attacker nearest the ball if within
        ``max_carrier_distance``, as an index into ``attackers``; -1 for none."""

        nearest_attacker = self.attacker_distances.argmin(axis=1)
        carrier: NDArray[np.intp] = np.where(
            self.carrier_distance <= self.max_carrier_distance, nearest_attacker, -1
        )
        return carrier

    @cached_property
    def carrier_frames(self) -> NDArray[np.intp]:
        """The frames with a ball carrier."""

        return np.flatnonzero(self.carrier >= 0)

    @cached_property
    def carrier_positions(self) -> NDArray[np.float64]:
        """(len(carrier_frames), 2): where the carrier is in each of those frames."""

        positions: NDArray[np.float64] = self.attackers[
            self.carrier_frames, self.carrier[self.carrier_frames]
        ]
        return positions

    @cached_property
    def opponent_distances(self) -> NDArray[np.float64]:
        """(len(carrier_frames), D): each defender's distance to the carrier."""

        distances: NDArray[np.float64] = np.linalg.norm(
            self.defenders[self.carrier_frames] - self.carrier_positions[:, None], axis=-1
        )
        return distances

    @cached_property
    def nearest_opponent(self) -> NDArray[np.intp]:
        """(len(carrier_frames),): the defender nearest the carrier, as an index into
        ``defenders``."""

        nearest: NDArray[np.intp] = self.opponent_distances.argmin(axis=1)
        return nearest

    @cached_property
    def teammate_distances(self) -> NDArray[np.float64]:
        """(len(carrier_frames), A - 1): the other attackers' distances to the carrier, nearest
        first."""

        attackers = self.attackers[self.carrier_frames]
        frames, players, coordinates = attackers.shape
        teammate = np.arange(players) != self.carrier[self.carrier_frames][:, None]
        teammates = attackers[teammate].reshape(frames, players - 1, coordinates)
        distances = np.linalg.norm(teammates - self.carrier_positions[:, None], axis=-1)
        return np.sort(distances, axis=1)

    def at_carrier_frames(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """(T,): `values`, one per carrier frame, in those frames; NaN in the others."""

        every_frame = np.full(len(self.carrier), np.nan)
        every_frame[self.carrier_frames] = values
        return every_frame
