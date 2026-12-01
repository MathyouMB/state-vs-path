# Exact k-nearest-neighbour index

Code: `src/nearest_neighbor_retrieval_algorithms/feature_index.py` (`FeatureIndex`).

`FeatureIndex.build(distance, situations)` computes each situation's per-frame
features with a `GroupedCostDistance` (`ball`, `multi_agent`, `interaction` or `end_state`,
whose one "frame" is its end state) and stores them all
in one float64 array, laid out the way the compiled kernels read candidates
((frames, features, situations)). The situations themselves are not kept, so the index
can be built from a generator far larger than memory would hold as `Situation`s.

`search(query, k, exclude_match=...)` is exact: it returns the same neighbours, with the
same distances and in the same order, as `BruteForceRetriever` on the corpus without
the query and the excluded match. It uses the distance's lower bound
(`distance_similarity_functions.dtw.lower_bounds`, or `weighted_mean_bounds`; see Flags)
to avoid scoring most of them:

1. Bound every stored situation from below (one pass over the stored features). For a
   variable-weight distance (`interaction`) this first bound is the cheap
   `always_active_lower_bounds`, and after step 2 the exact variable-weight bound is
   computed only for the situations it could not rule out.
2. Score the `2k` situations with the smallest bounds exactly; the k-th smallest
   distance so far is a threshold.
3. Score, in increasing order of bound and in batches, only the situations whose bound
   is at most the threshold, lowering the threshold as better neighbours are found.

A situation never scored has a bound above the final threshold, so its distance is
strictly larger than the k-th neighbour's: it can neither enter the result nor change
the order of ties (ties are broken by (match_id, id), as in brute force). Distances are
computed by the same kernel, on the same features, as the distance's `distances_to`,
so they are identical, not just close.

Memory: n x F x 8 bytes per situation (for 125 frames, 2 KB for `ball` and 13 KB for
`multi_agent`; 13 GB for a million `multi_agent` situations).

Flags: for a `FlaggedGroupedCostDistance` (`interaction`), each situation's per-frame
flags (is a ball carrier assigned) are stored too, (n, N) booleans, and passed to the
distance and bound kernels. A distance whose cost terms switch on and off
(`"rms_if_defined"`) or that has flags is bounded by
`weighted_mean_bounds.variable_weight_lower_bounds`; the others by
`lower_bounds.grouped_cost_lower_bounds`. NaN in an `"rms_if_defined"` column is a
legitimate "undefined" value there, as in the distance itself.

Threads: step 1, bounding every stored situation, is most of a query's time on a large
index; `threads` > 1 runs it on that many threads (`lower_bounds`), with identical
results. Steps 2-3 use the same threads to gather the candidates to score and to score them
(`grouped_cost_dtw`). The default, 1, suits callers that already run
in parallel processes.

Prefixes: `prefix(frames)` is the same index over each stored situation's first `frames`
frames (a view of the stored features, not a copy, and a shallow copy of the index, so it
costs nothing at any size), for searching with a query that is only that long so far: a
possession still unfolding (P4-c, `precedent_search`). It is exact when the per-frame
features are causal: each frame's features depend only on that frame and earlier ones
(fixed scales, a backward velocity lag), so the first `frames` rows of a stored situation's
features are the features of its first `frames` frames. `ball`'s are. `multi_agent`'s and
`interaction`'s are too, except that the team shape leaves out each team's goalkeeper,
picked over every frame it is given, so for a few situations a stored prefix leaves out a
different player from the same situation cut to `frames` frames
([precedent_search.md](precedent_search.md), "Where prefixes are not exact").
`tests/nearest_neighbor_retrieval_algorithms/test_feature_index.py` checks the prefixes
against brute force on cut situations for all three distances, on synthetic situations
whose keepers never change.
