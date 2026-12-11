# nearest_neighbor_retrieval_algorithms

Ways to find the `k` situations in a corpus closest to a query, using any
`DistanceFunction`. Each one implements `Retriever` from `base.py`.

- `base.py`: the `Retriever` interface and `SearchResult`, and what every retriever
  shares: argument checks (`check_k`), the corpus without the query (`other_candidates`,
  which rejects duplicate keys), distance validation (`checked_distance`) and the final
  ordering (`nearest`: ascending distance, ties by key)
- `brute_force.py`: `BruteForceRetriever`, scores every candidate, excludes
  the query by (match_id, id), ties broken by (match_id, id)
- `cascade.py`: `CascadeRetriever`, filter and refine: bounds every candidate with the
  distance's `lower_bounds_to`, scores candidates exactly in order of their bound, and
  stops once the next bound exceeds the k-th best distance. Its results are identical to
  `BruteForceRetriever`'s (same neighbours, distances and order). For a distance without
  a bound it is brute force. `search_with_stats` also reports how many candidates were
  scored exactly. On the full corpus (5,831 situations, k = 60) it scores about 4% of
  candidates for `ball` and `multi_agent`, and about 9% for `interaction` and its
  ablations.
- `feature_index.py`: `FeatureIndex`, built once over a corpus. It stores every
  situation's features (for a `GroupedCostDistance`: `ball`, `multi_agent`,
  `interaction`, whose per-frame carrier flags are stored too, or `end_state`, one frame) in one array, so a query
  only computes its own features. `interaction` is bounded in two stages: the cheap
  `always_active_lower_bounds` for every candidate, then the exact variable-weight bound
  only for those it keeps; the others use `lower_bounds`. With `threads`, bounding,
  gathering the candidates to score and the exact scores all run on that many threads. `search(query, k, exclude_match)`
  is exact, like the cascade: it returns the same neighbours, distances and order as
  brute force over the corpus without the query and the excluded match. It can be built
  from a generator (`size=`) without keeping the situations, for corpora of 10^5-10^6
  segments (about 13 KB per `multi_agent` segment, 17 KB per `interaction` one). On the
  full corpus a query takes about 2 ms for `ball`, 16 ms for `multi_agent` and 63 ms for
  `interaction` on one thread, measured before the distances became mirror-invariant
  (D29): a query and its mirror image are now both bounded and scored, and every bound and
  distance is the smaller of the two, so a query costs about twice as much and the stored
  features are unchanged. `prefix(frames)` is the same index over each situation's
  first `frames` frames (a view, no copy), for a query that is only that long so far, such as a
  possession still unfolding (P4-c). It is exact because every distance's per-frame features
  are causal: the first frames of a stored situation have the same features whether or not
  the rest of it is there.

- `state_index.py`: `StateIndex`, for the one-frame `end_state` distance in the live
  search. It stores every situation's end state after each of its frames
  (`state_trajectory`), and `prefix(frames)` is a one-frame `FeatureIndex` over the states
  after `frames` frames (a view, made once per length): the situations cut to the query's
  length, compared as the query is, so it equals brute force over the cut situations. On
  the full corpus the states take 216 MB. Like `FeatureIndex.build`, `build` takes a
  generator and its `size` for large generated corpora (the speed benchmark's), writing
  the states into one preallocated array in blocks of `BUILD_BLOCK` situations.

- `hybrid_index.py`: `HybridFeatureIndex`, a `FeatureIndex` of `end_state_dtw`'s sequences
  for the end-state hybrid, which is not one DTW: a candidate's bound is its exact end-state
  part plus the DTW's lower bound, and its score the hybrid distance. Its results equal brute
  force's (tested). Whole queries only (the speed benchmark's `end_state_hybrid`).

- `growing_search.py`: `GrowingSearch`, the k nearest situations to a query that grows a
  frame at a time, such as the possession in progress (problem statement (iv), D37). Its
  answer at every length is exactly `FeatureIndex.prefix(m).search`'s. When a query
  continues the last one, it updates that answer instead of searching again: every stored
  situation keeps the final terms of its lower bound, which grow by one term per frame, and
  the situations scored so far keep the edges of their DTW tables
  (`distance_similarity_functions.dtw.growing`), which grow by 21 cells per frame. A query
  that does not continue the last one starts again. Not for `end_state`, whose state is
  replaced, not extended, by a new frame. Only the speed benchmark uses it
  (`stratalign benchmark --growing`). Why and how: `docs/methods/growing_search.md`.

- `clustered_index.py`: `ClusteredFeatureIndex`, a `FeatureIndex` that also groups similar
  situations into a tree of boxes (per frame and feature, the min and max over the
  situations a box covers: 16 situations per smallest box, 8 boxes per box above). A box's
  bound is at most every situation's in it, so a search skips a box whose bound is above
  the k-th distance found so far without reading its situations. `search` returns exactly
  what `FeatureIndex.search` returns (prefixes too). It keeps a second copy of the features,
  blocked by box, so it needs a little more than twice the memory. Only the speed
  benchmark builds one (`stratalign benchmark --index clustered`); the defaults use
  `FeatureIndex`. Why and how: `docs/methods/clustered_index.md`. `build` puts the
  situations in order by `summary` (evenly spaced frames of the whole situation), which a
  subclass can replace.

- `prefix_signature_index.py`: `PrefixSignatureIndex`, a `ClusteredFeatureIndex` ordered by
  prefix signatures (P4-b, D38): each situation's features averaged over 0.4 s blocks,
  every block scaled by the share of query lengths that include it. Its top splits fall on
  the first blocks, so situations that start alike share boxes and a query that is only a
  prefix so far (the live search's) skips more of them. Its answers are exactly the
  clustered and flat indexes'. Only the speed benchmark builds one (`stratalign benchmark
  --index signatures`). Why and what it gains: `docs/methods/prefix_signatures.md`.

If the distance has `distances_to` (`distance_similarity_functions.base.BatchDistanceFunction`),
`BruteForceRetriever` scores all candidates in one batched call; the results are the same.
