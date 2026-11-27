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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.match import AWAY, HOME
from soccer_situation_domain.situation import Situation

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
DISPLACEMENT_SCALE_M = 10.0
GRID_X = 6
GRID_Y = 4
FEATURE_SIZE = 4 + 2 * GRID_X * GRID_Y + 4

Key = tuple[str, str]  # (match_id, situation_id)


class MissingSegmentObservationError(ValueError):
    """A segment has no ball observation, or a team with no observed player."""


def _occupancy(players: NDArray[np.float64]) -> NDArray[np.float64]:
    """(GRID_X * GRID_Y,) mean fraction of a team's observed players in each cell."""

    seen = ~np.isnan(players).any(axis=-1)  # (L, n)
    if not seen.any(axis=1).all():
        raise MissingSegmentObservationError("a frame has no observed player for a team")
    x = np.where(seen, players[..., 0], 0.0)  # unseen slots are masked out below
    y = np.where(seen, players[..., 1], 0.0)
    cx = np.clip(((x / PITCH_LENGTH_M + 0.5) * GRID_X).astype(np.int64, copy=False), 0, GRID_X - 1)
    cy = np.clip(((y / PITCH_WIDTH_M + 0.5) * GRID_Y).astype(np.int64, copy=False), 0, GRID_Y - 1)
    cells = np.where(seen, cx * GRID_Y + cy, 0)
    grid = np.zeros(GRID_X * GRID_Y)
    for frame in range(players.shape[0]):
        counts = np.bincount(cells[frame][seen[frame]], minlength=GRID_X * GRID_Y)
        grid += counts / seen[frame].sum()
    out: NDArray[np.float64] = grid / players.shape[0]
    return out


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
    seq = situation.tracking
    attackers, defenders = (
        (seq.home_players, seq.away_players)
        if possessing_team == HOME
        else (seq.away_players, seq.home_players)
    )
    n_segments = len(seq.ball) // segment_frames
    if n_segments == 0:
        raise ValueError(
            f"situation {situation.match_id}/{situation.id} has {len(seq.ball)} frames, "
            f"fewer than one segment ({segment_frames})"
        )

    rows = []
    for s in range(n_segments):
        frames = slice(s * segment_frames, (s + 1) * segment_frames)
        ball = seq.ball[frames]
        if np.isnan(ball).any():
            raise MissingSegmentObservationError(
                f"situation {situation.match_id}/{situation.id}: ball missing in segment {s}"
            )
        att, dfn = attackers[frames], defenders[frames]
        rows.append(
            np.concatenate(
                [
                    ball.mean(axis=0) / (PITCH_LENGTH_M, PITCH_WIDTH_M),
                    (ball[-1] - ball[0]) / DISPLACEMENT_SCALE_M,
                    _occupancy(att),
                    _occupancy(dfn),
                    _centroid_shift(att),
                    _centroid_shift(dfn),
                ]
            )
        )
    return np.array(rows, dtype=np.float64)


def situation_segment_features(
    situations: Sequence[Situation],
    possessing_teams: Mapping[Key, str],
    segment_frames: int,
) -> list[NDArray[np.float64]]:
    return [
        segment_features(s, possessing_teams[(s.match_id, s.id)], segment_frames)
        for s in situations
    ]


def _squared_distances(x: NDArray[np.float64], centres: NDArray[np.float64]) -> NDArray[np.float64]:
    d: NDArray[np.float64] = (
        (x * x).sum(axis=1)[:, None] - 2 * x @ centres.T + (centres * centres).sum(axis=1)[None]
    )
    return np.maximum(d, 0.0)


def kmeans(
    x: NDArray[np.float64],
    k: int,
    rng: np.random.Generator,
    iterations: int = 50,
) -> NDArray[np.float64]:
    """(k', D) cluster centres, k' = min(k, number of distinct rows); k-means++ then Lloyd."""

    distinct = np.unique(x, axis=0)
    k = min(k, len(distinct))
    if k < 1:
        raise ValueError("cannot cluster an empty set")
    centres = [distinct[rng.integers(len(distinct))]]
    for _ in range(1, k):
        d = _squared_distances(distinct, np.array(centres)).min(axis=1)
        centres.append(distinct[rng.choice(len(distinct), p=d / d.sum())])
    c = np.array(centres)
    for _ in range(iterations):
        assign = _squared_distances(x, c).argmin(axis=1)
        updated = c.copy()
        for j in range(k):
            members = x[assign == j]
            if len(members):
                updated[j] = members.mean(axis=0)
        if np.allclose(updated, c):
            break
        c = updated
    return c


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
        scale = np.where(scale > 1e-9, scale, 1.0)
        centres = kmeans((features - mean) / scale, vocabulary_size, rng, iterations)
        return cls(mean=mean, scale=scale, centres=centres)

    def tokens(self, features: NDArray[np.float64]) -> NDArray[np.int64]:
        """(n,) the nearest centre's index for each segment."""

        standard = (features - self.mean) / self.scale
        out: NDArray[np.int64] = _squared_distances(standard, self.centres).argmin(axis=1)
        return out
