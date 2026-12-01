"""play2vec step 1: cut a situation into short segments and map each segment to a token.

A segment is ``segment_frames`` consecutive frames. Its feature vector describes the
ball and both teams without referring to any particular player, so it does not depend
on player order or slot identity:

    ball_x, ball_y                    mean ball position (÷ 105 m, ÷ 68 m)
    ball_dx, ball_dy                  ball displacement over the segment (÷ 10 m)
    att_occupancy[GRID]               fraction of attacking players in each pitch cell
    def_occupancy[GRID]               the same for defenders
    att_dx, att_dy, def_dx, def_dy    team centroid displacement over the segment (÷ 10 m)

The occupancy grid is ``GRID_X`` x ``GRID_Y`` equal cells over the 105 x 68 m pitch,
averaged over the segment's frames; every observed player counts, goalkeepers included.
Situations must already be in the canonical orientation (possessing team attacks +x),
as for ``MultiAgentDistance``; the possessing team comes from an external lookup.

Tokens: ``SegmentTokenizer`` standardises the features (mean and standard deviation of
the fitting set) and clusters them with k-means (k-means++ start, Lloyd iterations).
A segment's token is its nearest cluster centre. This is the discrete "vocabulary" the
skip-gram step learns embeddings for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.match import AWAY, HOME
from soccer_situation_domain.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M
from soccer_situation_domain.situation import Situation

DISPLACEMENT_SCALE_M = 10.0
GRID_X = 6
GRID_Y = 4
BALL_FEATURES = 4  # ball_x, ball_y, ball_dx, ball_dy
OCCUPANCY_FEATURES = 2 * GRID_X * GRID_Y  # att_occupancy and def_occupancy
TEAM_SHIFT_FEATURES = 4  # att_dx, att_dy, def_dx, def_dy
FEATURE_SIZE = BALL_FEATURES + OCCUPANCY_FEATURES + TEAM_SHIFT_FEATURES
MIN_FEATURE_STD = 1e-9  # a feature with no more spread than this is left unscaled


class MissingSegmentObservationError(ValueError):
    """A segment has no ball observation, or a team with no observed player."""


def _occupancy(players: NDArray[np.float64]) -> NDArray[np.float64]:
    """(GRID_X * GRID_Y,) mean fraction of a team's observed players in each cell."""

    seen = ~np.isnan(players).any(axis=-1)  # (L, n)
    if not seen.any(axis=1).all():
        raise MissingSegmentObservationError("a frame has no observed player for a team")
    x = np.where(seen, players[..., 0], 0.0)  # unseen slots are masked out below
    y = np.where(seen, players[..., 1], 0.0)
    cell_column = np.clip(
        ((x / PITCH_LENGTH_M + 0.5) * GRID_X).astype(np.int64, copy=False), 0, GRID_X - 1
    )
    cell_row = np.clip(
        ((y / PITCH_WIDTH_M + 0.5) * GRID_Y).astype(np.int64, copy=False), 0, GRID_Y - 1
    )
    cells = np.where(seen, cell_column * GRID_Y + cell_row, 0)
    grid = np.zeros(GRID_X * GRID_Y)
    for frame in range(players.shape[0]):
        counts = np.bincount(cells[frame][seen[frame]], minlength=GRID_X * GRID_Y)
        grid += counts / seen[frame].sum()
    occupancy: NDArray[np.float64] = grid / players.shape[0]
    return occupancy


def _centroid_shift(players: NDArray[np.float64]) -> NDArray[np.float64]:
    centroids = np.nanmean(players, axis=1)  # (L, 2)
    shift: NDArray[np.float64] = (centroids[-1] - centroids[0]) / DISPLACEMENT_SCALE_M
    return shift


def segment_features(
    situation: Situation,
    possessing_team: str,
    segment_frames: int,
) -> NDArray[np.float64]:
    """(n_segments, FEATURE_SIZE) features of a situation's consecutive segments.

    Trailing frames that do not fill a whole segment are dropped.
    """

    if segment_frames < 2:
        raise ValueError(f"segment_frames must be >= 2, got {segment_frames}")
    if possessing_team not in (HOME, AWAY):
        raise ValueError(f"possessing team must be {HOME!r} or {AWAY!r}, got {possessing_team!r}")
    tracking = situation.tracking
    attackers, defenders = (
        (tracking.home_players, tracking.away_players)
        if possessing_team == HOME
        else (tracking.away_players, tracking.home_players)
    )
    n_segments = len(tracking.ball) // segment_frames
    if n_segments == 0:
        raise ValueError(
            f"situation {situation.match_id}/{situation.id} has {len(tracking.ball)} frames, "
            f"fewer than one segment ({segment_frames})"
        )

    rows = []
    for segment in range(n_segments):
        frames = slice(segment * segment_frames, (segment + 1) * segment_frames)
        ball = tracking.ball[frames]
        if np.isnan(ball).any():
            raise MissingSegmentObservationError(
                f"situation {situation.match_id}/{situation.id}: ball missing in segment {segment}"
            )
        segment_attackers, segment_defenders = attackers[frames], defenders[frames]
        rows.append(
            np.concatenate(
                [
                    ball.mean(axis=0) / (PITCH_LENGTH_M, PITCH_WIDTH_M),
                    (ball[-1] - ball[0]) / DISPLACEMENT_SCALE_M,
                    _occupancy(segment_attackers),
                    _occupancy(segment_defenders),
                    _centroid_shift(segment_attackers),
                    _centroid_shift(segment_defenders),
                ]
            )
        )
    return np.array(rows, dtype=np.float64)


def _squared_distances(
    points: NDArray[np.float64], centres: NDArray[np.float64]
) -> NDArray[np.float64]:
    squared: NDArray[np.float64] = (
        (points * points).sum(axis=1)[:, None]
        - 2 * points @ centres.T
        + (centres * centres).sum(axis=1)[None]
    )
    return np.maximum(squared, 0.0)


def kmeans(
    points: NDArray[np.float64],
    k: int,
    rng: np.random.Generator,
    iterations: int = 50,
) -> NDArray[np.float64]:
    """(k', D) cluster centres, k' = min(k, number of distinct rows); k-means++ then Lloyd."""

    distinct = np.unique(points, axis=0)
    k = min(k, len(distinct))
    if k < 1:
        raise ValueError("cannot cluster an empty set")
    seeds = [distinct[rng.integers(len(distinct))]]
    for _ in range(1, k):
        nearest_seed = _squared_distances(distinct, np.array(seeds)).min(axis=1)
        seeds.append(distinct[rng.choice(len(distinct), p=nearest_seed / nearest_seed.sum())])
    centres = np.array(seeds)
    for _ in range(iterations):
        nearest_centre = _squared_distances(points, centres).argmin(axis=1)
        updated = centres.copy()
        for cluster in range(k):
            members = points[nearest_centre == cluster]
            if len(members):
                updated[cluster] = members.mean(axis=0)
        if np.allclose(updated, centres):
            break
        centres = updated
    return centres


@dataclass(frozen=True)
class SegmentTokenizer:
    """Standardisation + k-means centres fitted on a training set of segment features."""

    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    centres: NDArray[np.float64]  # (V, FEATURE_SIZE), in standardised units

    @property
    def vocabulary_size(self) -> int:
        return len(self.centres)

    @classmethod
    def fit(
        cls,
        features: NDArray[np.float64],
        vocabulary_size: int,
        rng: np.random.Generator,
        iterations: int = 50,
    ) -> SegmentTokenizer:
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale = np.where(scale > MIN_FEATURE_STD, scale, 1.0)
        centres = kmeans((features - mean) / scale, vocabulary_size, rng, iterations)
        return cls(mean=mean, scale=scale, centres=centres)

    def tokens(self, features: NDArray[np.float64]) -> NDArray[np.int64]:
        """(n,) the nearest centre's index for each segment."""

        standard = (features - self.mean) / self.scale
        tokens: NDArray[np.int64] = _squared_distances(standard, self.centres).argmin(axis=1)
        return tokens
