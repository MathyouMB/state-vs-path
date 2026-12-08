# Lower bounds on the banded DTW distances

Code: `src/core/domain/distance_similarity_functions/dtw/lower_bounds.py` (`grouped_cost_lower_bounds`).

`grouped_cost_lower_bounds(query, candidates, terms, window)` returns, for each
candidate, a value that is never larger than `grouped_cost_dtw` with the same
arguments. A retriever can then skip a candidate whose bound already exceeds the k-th
best distance found so far, without changing the result (see
`nearest_neighbor_retrieval_algorithms.cascade`).

## The bound (LB_Keogh, generalised to weighted groups of features)

For candidate frame j, DTW only pairs it with query frames i in the band
`|i - j| <= window`. Over those frames the query's feature f lies between

    lower[j, f] = min(query[i, f]) and upper[j, f] = max(query[i, f]),

so for every such i, `|query[i, f] - c[j, f]| >= gap[j, f]`, the distance from
`c[j, f]` to `[lower, upper]` (0 inside it). Each cost term (RMS or Euclidean over
its columns) grows with every column's difference, so evaluating it on the gaps gives a
value no larger than the term at any (i, j) in the band; with fixed weights the same
holds for the weighted mean, the frame cost. Every warping path visits each candidate
frame at least once and frame costs are non-negative, so

    DTW(query, c) / n >= sum_j frame_bound(j) / n.

Floating point: the per-frame bound is computed with the same operations, in the same
order, as the frame cost, on values that are never larger, and rounding is monotone, so
`frame_bound(j) <= cost(i, j)` holds exactly. Only the final sums differ in length and
order, so the result is scaled down by `SAFETY_FACTOR` (1 - 1e-9), far more than the
rounding of a few hundred additions (about 1e-14 relative).

Only `"rms"` and `"norm"` terms are supported. An `"rms_if_defined"` term changes
the weights frame by frame, so the weighted mean is no longer monotone in the gaps; such
frame costs (the interaction distance's) are bounded by `weighted_mean_bounds` instead.

A candidate whose features contain NaN gets a bound of -inf, so a retriever always
scores it exactly (and sees the same result or error as brute force).
