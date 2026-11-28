# nearest_neighbor_retrieval_algorithms

Ways to find the `k` situations in a corpus closest to a query, using any
`DistanceFunction`. Each one implements `Retriever` from `base.py`.

- `base.py`: the `Retriever` interface and `SearchResult`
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
  situation's features (for a `GroupedCostDistance`: `ball`, `multi_agent` or
  `interaction`, whose per-frame carrier flags are stored too) in one array, so a query
  only computes its own features. `interaction` is bounded in two stages: the cheap
  `always_active_lower_bounds` for every candidate, then the exact variable-weight bound
  only for those it keeps; the others use `lower_bounds`. With `threads`, bounding,
  gathering the candidates to score and the exact scores all run on that many threads. `search(query, k, exclude_match)`
  is exact, like the cascade: it returns the same neighbours, distances and order as
  brute force over the corpus without the query and the excluded match. It can be built
  from a generator (`size=`) without keeping the situations, for corpora of 10^5-10^6
  segments (about 13 KB per `multi_agent` segment, 17 KB per `interaction` one). On the
  full corpus a query takes about 2 ms for `ball`, 16 ms for `multi_agent` and 63 ms for
  `interaction` on one thread. `prefix(frames)` is the same index over each situation's
  first `frames` frames (a view, no copy), for a query that is only that long so far, such as a
  possession still unfolding (P4-c). It is exact because every distance's per-frame features
  are causal: the first frames of a stored situation have the same features whether or not
  the rest of it is there.

If the distance has `distances_to` (`distance_similarity_functions.base.BatchDistanceFunction`),
`BruteForceRetriever` scores all candidates in one batched call; the results are the same.

`augmentation.py`: synthetic variants of real situations (mirror, time warp, player
permutation, jitter) and `augmented_corpus`, which yields the real situations then
seeded random variants up to a given size. **For speed benchmarks only, never for
quality claims (D15).** Variants keep their source's match and get ids containing `+aug`.

`benchmark.py`: `run_benchmark` builds a `FeatureIndex` at each corpus size (real
situations, then augmented ones) and times the same real queries, each excluding its own
match: build time, memory, latency (median, p95, max; bound and refine), pruning, and an
exhaustive-search check of a few queries per size. Latency is one query at a time, with
bounding on `config.threads` threads (default 1; the results are the same for any), and
`hardware_info` records the machine. Run it with `stratalign benchmark`.
