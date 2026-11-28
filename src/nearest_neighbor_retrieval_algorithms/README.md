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
  candidates for `ball` and `multi_agent`.

If the distance has `distances_to` (`distance_similarity_functions.base.BatchDistanceFunction`),
`BruteForceRetriever` scores all candidates in one batched call; the results are the same.
