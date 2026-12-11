"""An exact k-nearest-neighbour index for the end-state hybrid (``EndStateHybridDistance``).

The hybrid adds the end-state distance and the end-state DTW, so it is not one DTW, and a
``FeatureIndex`` cannot score it. ``HybridFeatureIndex`` stores the DTW's scaled end-state
sequences like a ``FeatureIndex`` does and changes two steps of its search:

- the bound on each candidate is the exact end-state part (from the last stored row) plus the
  DTW part's lower bound, which is never more than the hybrid distance;
- the exact score is the hybrid distance itself.

Everything else (which candidates are scored, in what order, and when the search stops) is
``FeatureIndex``'s, so its results equal brute force's.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import override

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions import (
    EndStateHybridDistance,
    end_state_distances,
    grouped_cost_dtw,
    grouped_cost_lower_bounds,
    nearer,
)
from soccer_situation_domain import Situation, SituationKey

from .feature_index import DEFAULT_BATCH, FeatureIndex


class HybridFeatureIndex(FeatureIndex):
    """Stored end-state sequences of a corpus, for exact k-NN under the end-state hybrid."""

    def __init__(
        self,
        hybrid: EndStateHybridDistance,
        features: NDArray[np.float64],
        keys: Sequence[SituationKey],
        batch: int = DEFAULT_BATCH,
        threads: int = 1,
    ) -> None:
        """Use ``build_hybrid``; this takes the DTW's features already laid out as (n, F, N)."""

        super().__init__(hybrid.dtw, features, keys, batch, threads)
        self.hybrid = hybrid

    @classmethod
    def build_hybrid(
        cls,
        hybrid: EndStateHybridDistance,
        situations: Iterable[Situation],
        size: int | None = None,
        batch: int = DEFAULT_BATCH,
        threads: int = 1,
    ) -> HybridFeatureIndex:
        """Store every situation's scaled end-state sequence once, as ``FeatureIndex.build``."""

        stored = FeatureIndex.build(hybrid.dtw, situations, size=size, batch=batch, threads=threads)
        return cls(hybrid, stored.features, stored.keys, batch, threads)

    @override
    def prefix(self, frames: int) -> FeatureIndex:
        raise NotImplementedError("the hybrid's end state is its last frame: it has no prefix")

    @override
    def _bounds(self, versions: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        """The exact end-state part plus the DTW part's lower bound, for every stored situation."""

        return nearer(
            [
                self.hybrid.weighting.combine(
                    end_state_distances(version, self.features),
                    grouped_cost_lower_bounds(
                        version,
                        self.features,
                        self.terms,
                        self.distance.window,
                        threads=self.threads,
                    ),
                )
                for version in versions
            ]
        )

    @override
    def _scored_chunk(
        self,
        query_features: NDArray[np.float64],
        query_flags: NDArray[np.bool_] | None,
        gathered: NDArray[np.float64],
        chunk: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        """The exact hybrid distance from one version of the query to the ``gathered`` rows."""

        over_time = grouped_cost_dtw(
            query_features, gathered, self.terms, self.distance.window, threads=self.threads
        )
        return self.hybrid.weighting.combine(
            end_state_distances(query_features, gathered), over_time
        )
