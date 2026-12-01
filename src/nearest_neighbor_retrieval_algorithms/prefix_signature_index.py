"""A clustered index whose tree is ordered for queries that are only a prefix so far.

``PrefixSignatureIndex.build(distance, situations)`` builds a ``ClusteredFeatureIndex`` whose
stored situations are put in order by their *prefix signatures* (``prefix_signatures``):
each situation's features averaged over 0.4 s blocks, every block counting by how many query
lengths include it. The tree's top splits then fall mostly on the first blocks, so
situations that start alike share boxes, and a short query rules out whole boxes. This is
the research program's prefix-signature indexing (P4-b: "coarse zone-sequence signatures so
a growing prefix maps to a stable, refinable candidate set").

Any order is exact (``clustered_index``), so ``search`` returns exactly what
``FeatureIndex.search`` returns, for prefixes too. Why and what it gains:
``docs/methods/prefix_signatures.md``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.dtw.banded import CostTerm
from soccer_situation_domain.tracking import FRAME_SECONDS

from .clustered_index import ClusteredFeatureIndex, column_scales

SIGNATURE_BLOCK_SECONDS = 0.4  # the default DTW window
SIGNATURE_BLOCK_FRAMES = round(SIGNATURE_BLOCK_SECONDS / FRAME_SECONDS)


def prefix_signatures(
    features: NDArray[np.float64], terms: Sequence[CostTerm]
) -> NDArray[np.float32]:
    """(N, D) each stored situation's signature, for ``similarity_order``.

    Per block of ``SIGNATURE_BLOCK_FRAMES`` frames, the mean of each column ``terms`` use,
    scaled as ``ordering_summary`` scales it (``column_scales``) and by the square root of
    the block's share of query lengths: of the lengths 1 to n frames, the share that include
    the block's first frame. ``similarity_order`` splits on the column of largest variance,
    so a block's spread counts in proportion to that share. NaN becomes 0.
    """

    frame_count, _, count = features.shape
    columns = [column for term in terms for column in term.columns]
    scales = column_scales(terms)
    firsts = range(0, frame_count, SIGNATURE_BLOCK_FRAMES)
    signatures = np.empty((count, len(firsts) * len(columns)), dtype=np.float32)
    for position, first in enumerate(firsts):
        block = features[first : first + SIGNATURE_BLOCK_FRAMES][:, columns, :]
        share = (frame_count - first) / frame_count
        means = block.mean(axis=0) * (scales * np.sqrt(share))[:, None]
        signatures[:, position * len(columns) : (position + 1) * len(columns)] = means.T
    np.nan_to_num(signatures, copy=False, nan=0.0)
    return signatures


class PrefixSignatureIndex(ClusteredFeatureIndex):
    """A ``ClusteredFeatureIndex`` ordered by prefix signatures instead of by evenly spaced
    frames of the whole situation."""

    @staticmethod
    def summary(features: NDArray[np.float64], terms: Sequence[CostTerm]) -> NDArray[np.float32]:
        return prefix_signatures(features, terms)
