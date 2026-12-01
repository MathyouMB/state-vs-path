"""An exact k-NN index whose stored situations are grouped into a tree of boxes.

``ClusteredFeatureIndex.build(distance, situations)`` builds a ``FeatureIndex``, puts similar
situations next to each other (``similarity_order``), and stores a tree of boxes over them: the
per-frame, per-feature min and max of each run of ``leaf_size`` situations, then of each run of
``fanout`` such boxes, and so on up. A box's lower bound (``lower_bounds.box_lower_bounds``) is
at most the bound of every situation in it, so a search skips a box whose bound is above the
k-th distance found so far without reading the situations inside it.

``search`` returns exactly what ``FeatureIndex.search`` returns. Why it is exact, how the order
is made and what it costs: ``docs/methods/clustered_index.md``.
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from distance_similarity_functions.base import GroupedCostDistance
from distance_similarity_functions.dtw.banded import CostTerm
from distance_similarity_functions.dtw.lower_bounds import (
    SAFETY_FACTOR,
    blocked,
    box_lower_bounds,
    query_envelope,
)
from distance_similarity_functions.dtw.weighted_mean_bounds import always_active_terms
from soccer_situation_domain.situation import Situation, SituationKey, situation_key

from .base import check_k, check_positive_integer
from .feature_index import (
    DEFAULT_BATCH,
    FIRST_SCORED_PER_NEIGHBOUR,
    FeatureIndex,
    IndexHit,
    IndexSearchStats,
    kth_distance,
)

DEFAULT_LEAF_SIZE = 16  # situations per smallest box
DEFAULT_FANOUT = 8  # boxes per box on every level above
SEED_LEAVES = 8  # smallest boxes opened first, best first, for a first threshold
SUMMARY_FRAMES = 16  # evenly spaced frames of each situation that similarity_order compares

Envelope = tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class BoxTier:
    """``count`` items (stored situations, or boxes) in blocks of ``width``, as
    ``lower_bounds.box_lower_bounds`` reads them: block b holds items ``[b * width,
    (b + 1) * width)``. For situations ``lower`` and ``upper`` are the same array."""

    lower: NDArray[np.float64]  # (blocks, n, F, width): per frame and feature, the min
    upper: NDArray[np.float64]  # the max
    count: int

    @property
    def width(self) -> int:
        return int(self.lower.shape[3])

    @property
    def nbytes(self) -> int:
        shared = self.upper is self.lower
        return int(self.lower.nbytes + (0 if shared else self.upper.nbytes))

    def cut(self, frames: int) -> BoxTier:
        lower = self.lower[:, :frames]
        upper = lower if self.upper is self.lower else self.upper[:, :frames]
        return BoxTier(lower, upper, self.count)


class ClusteredFeatureIndex(FeatureIndex):
    """A ``FeatureIndex`` whose situations are ordered by similarity and covered by boxes."""

    def __init__(
        self,
        distance: GroupedCostDistance,
        features: NDArray[np.float64],
        keys: Sequence[SituationKey],
        batch: int = DEFAULT_BATCH,
        threads: int = 1,
        flags: NDArray[np.bool_] | None = None,
        leaf_size: int = DEFAULT_LEAF_SIZE,
        fanout: int = DEFAULT_FANOUT,
    ) -> None:
        """Use ``build``; this takes features already in their stored order (any order is
        exact, and a similar-first one prunes more)."""

        super().__init__(distance, features, keys, batch, threads, flags)
        check_tree_shape(leaf_size, fanout)
        self.leaf_size = leaf_size
        self.fanout = fanout
        self.bound_terms, self.bound_share = bound_terms(
            self.terms, self.variable_weights, self.flag_weight, self.flags is not None
        )
        self.tiers = box_tiers(self.features, leaf_size, fanout)
        self._match_sizes = np.bincount(self._matches, minlength=len(self._match_code))

    @classmethod
    def build(
        cls,
        distance: GroupedCostDistance,
        situations: Iterable[Situation],
        size: int | None = None,
        batch: int = DEFAULT_BATCH,
        threads: int = 1,
        leaf_size: int = DEFAULT_LEAF_SIZE,
        fanout: int = DEFAULT_FANOUT,
    ) -> ClusteredFeatureIndex:
        """Featurise ``situations`` as ``FeatureIndex.build`` does, then order and box them."""

        check_tree_shape(leaf_size, fanout)
        flat = FeatureIndex.build(distance, situations, size, batch, threads)
        terms, _ = bound_terms(
            flat.terms, flat.variable_weights, flat.flag_weight, flat.flags is not None
        )
        order = similarity_order(cls.summary(flat.features, terms), leaf_size, fanout)
        reorder_in_place(flat.features, flat.flags, order)
        keys = [flat.keys[i] for i in order]
        return cls(distance, flat.features, keys, batch, threads, flat.flags, leaf_size, fanout)

    @staticmethod
    def summary(features: NDArray[np.float64], terms: Sequence[CostTerm]) -> NDArray[np.float32]:
        """The coarse features ``build`` puts the situations in order by
        (``similarity_order``): ``ordering_summary``'s evenly spaced frames."""

        return ordering_summary(features, terms)

    def cut_to(self, frames: int) -> None:
        super().cut_to(frames)
        self.tiers = [tier.cut(frames) for tier in self.tiers]

    @property
    def nbytes(self) -> int:
        return super().nbytes + sum(tier.nbytes for tier in self.tiers)

    def search_with_stats(
        self, query: Situation, k: int, exclude_match: str | None = None
    ) -> tuple[list[IndexHit], IndexSearchStats]:
        """The k nearest stored situations to ``query``, nearest first, exactly as
        ``FeatureIndex.search_with_stats`` finds them."""

        check_k(k)
        start = time.perf_counter()
        versions, query_flags = self._query_features(query)
        excluded = self._match_code.get(exclude_match, -1) if exclude_match is not None else -1
        own = self._row.get(situation_key(query), -1)
        candidates = self._candidate_count(excluded, own)
        if candidates == 0:
            return [], IndexSearchStats(0, 0, time.perf_counter() - start, 0.0, bounded=0)
        envelopes = [query_envelope(version, self.distance.window) for version in versions]

        opener = _LeafOpener(self, versions, query_flags, envelopes, k, excluded, own)
        seeds = self._best_leaves(envelopes, SEED_LEAVES)
        opener.open(seeds)
        leaves, leaf_bounds = self._leaves_within(envelopes, opener.threshold())
        unopened = ~np.isin(leaves, seeds)
        leaves, leaf_bounds = leaves[unopened], leaf_bounds[unopened]
        order = np.argsort(leaf_bounds, kind="stable")
        leaves, leaf_bounds = leaves[order], leaf_bounds[order]
        begin, batch = 0, SEED_LEAVES
        while begin < len(leaves) and leaf_bounds[begin] <= opener.threshold():
            chunk = slice(begin, begin + batch)
            opener.open(leaves[chunk][leaf_bounds[chunk] <= opener.threshold()])
            begin, batch = begin + batch, batch * 2

        scored_rows, scored_values = opener.scored_rows, opener.scored_values
        scored = np.concatenate(scored_rows) if scored_rows else np.empty(0, dtype=np.int64)
        values = np.concatenate(scored_values) if scored_values else np.empty(0)
        hits = self._nearest(scored, values, k)
        stats = IndexSearchStats(
            candidates=candidates,
            scored=len(scored),
            bound_seconds=time.perf_counter() - start - opener.refine_seconds,
            refine_seconds=opener.refine_seconds,
            second_stage=opener.second_stage,
            bounded=opener.bounded,
        )
        return hits, stats

    def _candidate_count(self, excluded: int, own: int) -> int:
        """Stored situations neither in the excluded match nor the query itself."""

        count = len(self) - (int(self._match_sizes[excluded]) if excluded >= 0 else 0)
        if own >= 0 and self._matches[own] != excluded:
            count -= 1
        return count

    def _best_leaves(self, envelopes: list[Envelope], count: int) -> NDArray[np.int64]:
        """Up to ``count`` smallest boxes, walking down from the top box with the smallest
        bound first."""

        top = len(self.tiers) - 1
        boxes, bounds = self._top_bounds(envelopes)
        heap = [(float(bound), top, int(box)) for box, bound in zip(boxes, bounds, strict=True)]
        heapq.heapify(heap)
        leaves: list[int] = []
        while heap and len(leaves) < count:
            _, tier, box = heapq.heappop(heap)
            if tier == 1:
                leaves.append(box)
                continue
            children, child_bounds = self._child_bounds(
                envelopes, tier - 1, np.array([box], dtype=np.int64)
            )
            for child, bound in zip(children, child_bounds, strict=True):
                heapq.heappush(heap, (float(bound), tier - 1, int(child)))
        return np.array(leaves, dtype=np.int64)

    def _leaves_within(
        self, envelopes: list[Envelope], threshold: float
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """The smallest boxes whose bound, and every enclosing box's, is at most
        ``threshold``, with their bounds: one level of the tree at a time."""

        boxes, bounds = self._top_bounds(envelopes)
        for tier in range(len(self.tiers) - 2, 0, -1):
            boxes, bounds = self._child_bounds(envelopes, tier, boxes[bounds <= threshold])
        keep = bounds <= threshold
        return boxes[keep], bounds[keep]

    def _top_bounds(
        self, envelopes: list[Envelope]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Every box of the top level, and its bound (the top tier is one block)."""

        return self._child_bounds(envelopes, len(self.tiers) - 1, np.zeros(1, dtype=np.int64))

    def _child_bounds(
        self, envelopes: list[Envelope], tier: int, parents: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """The items of ``self.tiers[tier]`` in blocks ``parents`` (the children of those
        boxes), and their bounds. Situations (tier 0) are bounded as ``FeatureIndex`` first
        bounds them."""

        items = self.tiers[tier]
        begins = parents * items.width
        sizes = np.minimum(items.width, items.count - begins)
        children = expand_ranges(np.stack([begins, begins + sizes], axis=1))
        if not self.bound_terms:
            return children, np.zeros(len(children))
        bounds = box_lower_bounds(
            envelopes, items.lower, items.upper, self.bound_terms, parents, sizes, self.threads
        )
        if self.variable_weights:
            bounds = bounds * self.bound_share * SAFETY_FACTOR
        return children, bounds

    def _allowed(self, rows: NDArray[np.int64], excluded: int, own: int) -> NDArray[np.bool_]:
        allowed: NDArray[np.bool_] = (self._matches[rows] != excluded) & (rows != own)
        return allowed


class _LeafOpener:
    """One search's scored candidates, filled in by opening smallest boxes."""

    def __init__(
        self,
        index: ClusteredFeatureIndex,
        versions: list[NDArray[np.float64]],
        query_flags: NDArray[np.bool_] | None,
        envelopes: list[Envelope],
        k: int,
        excluded: int,
        own: int,
    ) -> None:
        self.index = index
        self.versions = versions
        self.query_flags = query_flags
        self.envelopes = envelopes
        self.k = k
        self.excluded = excluded
        self.own = own
        self.scored_rows: list[NDArray[np.int64]] = []
        self.scored_values: list[NDArray[np.float64]] = []
        self.bounded = 0
        self.second_stage = 0
        self.refine_seconds = 0.0

    def threshold(self) -> float:
        """The k-th smallest distance so far (inf while fewer than k are scored)."""

        return kth_distance(self.scored_values, self.k)

    def open(self, leaves: NDArray[np.int64]) -> None:
        """Bound the candidates in ``leaves`` and score, as ``FeatureIndex`` does, those
        whose bound is at most the threshold."""

        if len(leaves) == 0:
            return
        index = self.index
        rows, bounds = index._child_bounds(self.envelopes, 0, leaves)
        keep = index._allowed(rows, self.excluded, self.own) & (bounds <= self.threshold())
        rows, bounds = rows[keep], bounds[keep]
        self.bounded += len(rows)
        start = time.perf_counter()
        done = np.zeros(len(rows), dtype=np.bool_)
        first = FIRST_SCORED_PER_NEIGHBOUR * self.k
        if not self.scored_values and len(rows) > first:
            initial = np.argpartition(bounds, first - 1)[:first]
            index._score(
                self.versions, self.query_flags, rows[initial], self.scored_rows, self.scored_values
            )
            done[initial] = True
        stage, stage_seconds = index._refine(
            self.versions,
            self.query_flags,
            rows,
            bounds,
            done,
            self.k,
            self.scored_rows,
            self.scored_values,
        )
        self.second_stage += stage
        self.refine_seconds += time.perf_counter() - start - stage_seconds


def check_tree_shape(leaf_size: int, fanout: int) -> None:
    check_positive_integer("leaf_size", leaf_size)
    if isinstance(fanout, bool) or not isinstance(fanout, int) or fanout < 2:
        raise ValueError(f"fanout must be an integer >= 2, got {fanout!r}")


def bound_terms(
    terms: Sequence[CostTerm], variable_weights: bool, flag_weight: float, has_flags: bool
) -> tuple[list[CostTerm], float]:
    """The terms the boxes are bounded on, and the share of the weight they carry: all of
    them, or for a variable-weight distance the always-active ones
    (``weighted_mean_bounds.always_active_lower_bounds``)."""

    if variable_weights:
        return always_active_terms(terms, flag_weight, has_flags)
    return list(terms), 1.0


def ordering_summary(
    features: NDArray[np.float64], terms: Sequence[CostTerm]
) -> NDArray[np.float32]:
    """(N, D) coarse features of each stored situation for ``similarity_order``.

    ``SUMMARY_FRAMES`` evenly spaced frames of the columns ``terms`` use, each scaled by
    its term's weight per column, so a unit of difference counts as it does in the cost.
    NaN becomes 0.
    """

    frame_count, _, count = features.shape
    frames = np.unique(
        np.linspace(0, frame_count - 1, min(frame_count, SUMMARY_FRAMES)).round().astype(np.int64)
    )
    columns = [column for term in terms for column in term.columns]
    scales = column_scales(terms)
    summary = np.empty((count, len(frames) * len(columns)), dtype=np.float32)
    for position, frame in enumerate(frames):
        block = slice(position * len(columns), (position + 1) * len(columns))
        summary[:, block] = (features[frame][columns] * scales[:, None]).T
    np.nan_to_num(summary, copy=False, nan=0.0)
    return summary


def column_scales(terms: Sequence[CostTerm]) -> NDArray[np.float64]:
    """Each column ``terms`` use, in order, scaled by its term's weight per column, so a unit
    of difference counts as it does in the frame cost."""

    return np.array(
        [
            term.weight / (1.0 if term.kind == "norm" else np.sqrt(len(term.columns)))
            for term in terms
            for _ in term.columns
        ]
    )


def similarity_order(
    summary: NDArray[np.float32], leaf_size: int, fanout: int
) -> NDArray[np.int64]:
    """An order of the N rows of ``summary`` that keeps similar rows together.

    A k-d split: each run of rows is split at a median of its most spread-out column,
    recursively, until a run fits in one leaf. Every split point is a multiple of the largest
    box size (``leaf_size * fanout**i``) smaller than the run, so each box of ``box_tiers``
    covers one subtree.
    """

    count = len(summary)
    order = np.arange(count, dtype=np.int64)
    sizes = [leaf_size]
    while sizes[-1] * fanout < count:
        sizes.append(sizes[-1] * fanout)
    runs = [(0, count)]
    while runs:
        begin, end = runs.pop()
        length = end - begin
        if length <= leaf_size:
            continue
        box = max(size for size in sizes if size < length)
        half = (length + 1) // 2
        split = math.ceil(half / box) * box
        rows = order[begin:end]
        values = summary[rows]
        column = int(np.argmax(values.var(axis=0)))
        order[begin:end] = rows[np.argpartition(values[:, column], split)]
        runs.append((begin, begin + split))
        runs.append((begin + split, end))
    return order


def reorder_in_place(
    features: NDArray[np.float64], flags: NDArray[np.bool_] | None, order: NDArray[np.int64]
) -> None:
    """Put the stored situations (last axis) in ``order``, one frame at a time, so only one
    frame's worth of extra memory is needed."""

    for frame in range(features.shape[0]):
        features[frame] = features[frame][:, order]
        if flags is not None:
            flags[frame] = flags[frame][order]


def box_tiers(features: NDArray[np.float64], leaf_size: int, fanout: int) -> list[BoxTier]:
    """The stored situations in blocks of ``leaf_size``, then the boxes over them, each level
    in blocks of ``fanout``, up to a top level of at most ``fanout`` boxes in one block.

    A NaN anywhere in a box's situations makes its min and max NaN, and its bound -inf, so
    the search always opens it.
    """

    rows = blocked(features, leaf_size)
    tiers = [BoxTier(rows, rows, features.shape[2])]
    lower, upper, children = features, features, leaf_size
    while True:
        starts = np.arange(0, lower.shape[2], children)
        lower = np.minimum.reduceat(lower, starts, axis=2)
        upper = np.maximum.reduceat(upper, starts, axis=2)
        count = lower.shape[2]
        width = min(count, fanout)
        tiers.append(BoxTier(blocked(lower, width), blocked(upper, width), count))
        if count <= fanout:
            return tiers
        children = fanout


def expand_ranges(ranges: NDArray[np.int64]) -> NDArray[np.int64]:
    """The integers of every [begin, end) range, one range after another."""

    lengths = ranges[:, 1] - ranges[:, 0]
    if len(ranges) == 0 or lengths.sum() == 0:
        return np.empty(0, dtype=np.int64)
    offsets = np.repeat(ranges[:, 0] - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths)
    expanded: NDArray[np.int64] = np.arange(int(lengths.sum()), dtype=np.int64) + offsets
    return expanded
