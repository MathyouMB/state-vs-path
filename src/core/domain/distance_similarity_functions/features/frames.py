"""One situation's tracking as the features read it: who is on the pitch, the outfield players,
the ball carrier, and the other steps several features share, each computed once."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.checks import MissingBallObservationError
from soccer_situation_domain import (
    AWAY,
    FRAME_SECONDS,
    HOME,
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    TrackingSequence,
)

MIN_PLAYERS_PER_TEAM = 7
DEFAULT_MAX_CARRIER_DISTANCE_M = 2.0
DEFAULT_VELOCITY_LAG_FRAMES = round(0.2 / FRAME_SECONDS)
ONE_SECOND_FRAMES = round(1.0 / FRAME_SECONDS)
LANE_CLEARANCE_M = 2.0
CONTROL_CELL_M = 1.0
# Frames whose Voronoi control is computed together: about 20 MB of work arrays.
CONTROL_FRAMES_AT_ONCE = 25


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


def control_cells() -> NDArray[np.float64]:
    """(C, 2): the centres of the ``CONTROL_CELL_M`` squares the pitch is divided into."""

    x = np.arange(-PITCH_LENGTH_M / 2, PITCH_LENGTH_M / 2, CONTROL_CELL_M) + CONTROL_CELL_M / 2
    y = np.arange(-PITCH_WIDTH_M / 2, PITCH_WIDTH_M / 2, CONTROL_CELL_M) + CONTROL_CELL_M / 2
    cell_x, cell_y = np.meshgrid(x, y, indexing="ij")
    return np.column_stack([cell_x.ravel(), cell_y.ravel()])


def check_carrier_settings(max_carrier_distance: float, velocity_lag_frames: int) -> None:
    """A ValueError unless the carrier distance is positive and the lag a positive integer."""

    if not (np.isfinite(max_carrier_distance) and max_carrier_distance > 0):
        raise ValueError(f"max_carrier_distance must be > 0, got {max_carrier_distance!r}")
    if isinstance(velocity_lag_frames, bool) or not isinstance(velocity_lag_frames, int):
        raise ValueError(f"velocity_lag_frames must be an integer, got {velocity_lag_frames!r}")
    if velocity_lag_frames < 1:
        raise ValueError(f"velocity_lag_frames must be >= 1, got {velocity_lag_frames!r}")


def validated_frames(
    tracking: TrackingSequence,
    possessing_team: str,
    max_carrier_distance: float = DEFAULT_MAX_CARRIER_DISTANCE_M,
    velocity_lag_frames: int = DEFAULT_VELOCITY_LAG_FRAMES,
) -> Frames:
    """``Frames`` of `tracking`, once the settings, the possessing team and the ball are
    checked: a ``ValueError`` for an invalid setting, an unknown team or no ball positions, a
    ``MissingBallObservationError`` for a missing one."""

    check_carrier_settings(max_carrier_distance, velocity_lag_frames)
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

    ``possessing_team`` is None for a distance that reads only the ball; the players cannot
    be read then.

    ``max_carrier_distance`` is how near the ball the nearest attacker must be to carry it;
    ``velocity_lag_frames`` is the lag of every backward-difference velocity.
    """

    tracking: TrackingSequence
    possessing_team: str | None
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
        if self.possessing_team is None:
            raise ValueError("these frames have no possessing team, so no players")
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

    def velocity_over(self, positions: NDArray[np.float64], lag: int) -> NDArray[np.float64]:
        """``backward_velocity`` of `positions` over `lag` frames at every frame, NaN before."""

        velocity = np.full(positions.shape, np.nan)
        velocity[lag:] = backward_velocity(positions, self.times, lag)
        return velocity

    @cached_property
    def ball_velocity_over_1s(self) -> NDArray[np.float64]:
        """(T, 2), over ``ONE_SECOND_FRAMES``; NaN before."""

        return self.velocity_over(self.ball, ONE_SECOND_FRAMES)

    @cached_property
    def attacking_centroid_velocity_over_1s(self) -> NDArray[np.float64]:
        return self.velocity_over(self.attacking_centroid, ONE_SECOND_FRAMES)

    @cached_property
    def defending_centroid_velocity_over_1s(self) -> NDArray[np.float64]:
        return self.velocity_over(self.defending_centroid, ONE_SECOND_FRAMES)

    @cached_property
    def attacker_velocities(self) -> NDArray[np.float64]:
        """(T, A, 2): each attacker's velocity over ``velocity_lag_frames``, NaN before."""

        return self.lagged_velocity(self.attackers)

    @cached_property
    def defender_velocities(self) -> NDArray[np.float64]:
        """(T, D, 2): each defender's velocity over ``velocity_lag_frames``, NaN before."""

        return self.lagged_velocity(self.defenders)

    @cached_property
    def nearest_attacker(self) -> NDArray[np.intp]:
        """(T,): the attacker nearest the ball, carrying it or not, as an index into
        ``attackers``."""

        nearest: NDArray[np.intp] = self.attacker_distances.argmin(axis=1)
        return nearest

    @cached_property
    def nearest_defender(self) -> NDArray[np.intp]:
        """(T,): the defender nearest the ball, as an index into ``defenders``."""

        nearest: NDArray[np.intp] = self.defender_distances.argmin(axis=1)
        return nearest

    @cached_property
    def sorted_defender_distances(self) -> NDArray[np.float64]:
        """(T, D): the defenders' distances to the ball, nearest first."""

        return np.sort(self.defender_distances, axis=1)

    @cached_property
    def offside_line_x(self) -> NDArray[np.float64]:
        """(T,): the x of the second-last defender, keeper included."""

        second_last: NDArray[np.float64] = np.sort(self.defenders[..., 0], axis=1)[:, -2]
        return second_last

    @cached_property
    def passing_lanes(self) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
        """(T, A) whether the straight line from the ball to each attacker has no defender
        within ``LANE_CLEARANCE_M`` (False for the attacker nearest the ball, the passer), and
        (T, A) each line's length."""

        start = self.ball[:, None, None]  # (T, 1, 1, 2)
        lane = self.attackers[:, :, None] - start  # (T, A, 1, 2)
        defenders = self.defenders[:, None]  # (T, 1, D, 2)
        length_squared = (lane**2).sum(axis=-1)
        along = ((defenders - start) * lane).sum(axis=-1) / np.maximum(length_squared, 1e-12)
        closest = start + np.clip(along, 0.0, 1.0)[..., None] * lane
        clearance = np.linalg.norm(defenders - closest, axis=-1)  # (T, A, D)

        open_lanes = (clearance > LANE_CLEARANCE_M).all(axis=2)
        open_lanes[np.arange(len(self.ball)), self.nearest_attacker] = False
        return open_lanes, np.sqrt(length_squared[..., 0])

    @cached_property
    def attacking_control(self) -> NDArray[np.bool_]:
        """(T, C): whether an attacker is the player nearest each of ``control_cells`` (its
        Voronoi cell), ties to the defenders."""

        cells = control_cells()
        control = np.empty((len(self.ball), len(cells)), dtype=np.bool_)
        for start in range(0, len(self.ball), CONTROL_FRAMES_AT_ONCE):
            frames = slice(start, start + CONTROL_FRAMES_AT_ONCE)
            control[frames] = _nearest_score(self.attackers[frames], cells) < _nearest_score(
                self.defenders[frames], cells
            )

        return control

    def attacking_share(self, region: NDArray[np.bool_]) -> NDArray[np.float64]:
        """(T,): the share of the cells in `region` ((C,) or (T, C)) an attacker controls,
        NaN where the region is empty."""

        region = np.broadcast_to(region, self.attacking_control.shape)
        cells = region.sum(axis=1)
        controlled = (self.attacking_control & region).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            share: NDArray[np.float64] = controlled / cells

        return share


def _nearest_score(players: NDArray[np.float64], cells: NDArray[np.float64]) -> NDArray[np.float64]:
    """(F, C): per frame, each cell's squared distance to the nearest of `players` (F, P, 2),
    less the cell's own squared norm, which is the same for both teams."""

    cross = players @ cells.T  # (F, P, C)
    score = (players**2).sum(axis=-1)[..., None] - 2 * cross
    nearest: NDArray[np.float64] = score.min(axis=1)
    return nearest
