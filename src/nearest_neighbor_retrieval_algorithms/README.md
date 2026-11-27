# nearest_neighbor_retrieval_algorithms

Ways to find the `k` situations in a corpus closest to a query, using any
`DistanceFunction`. Each one implements `Retriever` from `base.py`.

- `base.py`: the `Retriever` interface and `SearchResult`
- `brute_force.py`: `BruteForceRetriever`, scores every candidate, excludes
  the query by (match_id, id), ties broken by (match_id, id)

If the distance has `distances_to` (`distance_similarity_functions.base.BatchDistanceFunction`),
`BruteForceRetriever` scores all candidates in one batched call; the results are the same.
