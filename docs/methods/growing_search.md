# Searching a possession as it grows

Code: `src/nearest_neighbor_retrieval_algorithms/growing_search.py` (`GrowingSearch`),
`src/distance_similarity_functions/dtw/growing.py` (`grow_tables`). Decision: D36.

## Why

The live search (P4-c, D19) asks, at every frame of a possession, for the k situations
nearest to the possession so far: a query of m frames compared with the first m frames of
every stored situation (`FeatureIndex.prefix`, [feature_index.md](feature_index.md)). A
fresh search at each frame repeats almost all of the last frame's work. At 10^6 situations
that costs 48-263 ms per search under `multi_agent` and 112-1,072 ms under `interaction`
(D35), while a new frame arrives every 40 ms. The research program asks for the opposite:
"incremental maintenance of the result set as the live prefix grows" (Project 4, problem
statement (iv)), with "DTW matrices [that] extend by columns" and "candidates [that] prune
monotonically" (P4-c).

`GrowingSearch` keeps what the last frame's search learned and updates it. Its answer at
every length is exactly `FeatureIndex.prefix(m).search`'s: the same neighbours, distances
and order.

## Growing the DTW tables

When the possession gains a frame, the query and every stored prefix gain one too. A cell
(i, j) of the DTW table depends only on cells above and to the left of it, so the table of
the m-frame pair is the top-left corner of the (m + 1)-frame pair's, cell for cell. Going
from m to m + 1 frames adds only the new last row and column of the band: the cells
(m + 1, j) and (j, m + 1) for j from m + 1 - window to m, and the corner (m + 1, m + 1).
Those need only the band cells of the old last row and column, so a table is kept as its
edges, `2 * window + 1` cells per situation (21 at the default 0.4 s window), not the table.

Every new cell is computed with the frame cost and the recursion of
`banded.grouped_cost_dtw` (`frame_costs` and `min3`, shared), on the same values. Each cell's
value is the same whatever order the cells are computed in, so the grown distance equals a
fresh `grouped_cost_dtw` of the two prefixes exactly, not approximately;
`tests/distance_similarity_functions/dtw/test_growing.py` checks it at every length, for
every kind of cost term, with flags, and for windows from 0 to longer than the query.

A frame therefore costs a situation already scored 21 cells, where scoring it afresh at m
frames costs about 21 m.

## Tables set aside

Most of the situations scored are not, in the end, among the k nearest, and growing their
tables every frame is wasted. The edges give a bound for later: every cell of a longer
table adds a non-negative frame cost to a cell of the current last row or column, so the
table's cumulative cost at any later length is at least its *floor*, its smallest edge cell
(over both versions of the query). In floating point too, since adding a non-negative
value never lowers a sum.

So a table whose floor keeps it above the k-th distance (the floor over the length) is set
aside: kept, but not grown. It comes back when the larger of its floor and its final-terms
sum, over the length, is at most the k-th distance again. It then catches up on the frames
it missed from the edges it stopped with, which costs exactly what growing it every frame
would have, and only for the tables that come back. Nothing is thrown away and scored again.

A table is set aside only if its floor keeps it out of reach for at least another window of
frames (the floor over the length plus `window`). A table just above the k-th distance
stays in use, so that it is not set aside and brought back frame after frame.

## A lower bound that only grows

`FeatureIndex`'s lower bound ([lower_bounds.md](lower_bounds.md),
[weighted_mean_bounds.md](weighted_mean_bounds.md)) is a sum of one term per stored frame
j, divided by the length. Term j compares stored frame j with the query's envelope over the
band of query frames i, `|i - j| <= window`. While the query is m frames long that band ends
at frame m, so the term can still change as frames arrive, but once `j + window <= m` the
band is complete and the term is final.

So every stored situation keeps, per version of the query (it and its mirror image, D29),
the sum of its final terms. Each new query frame completes one more frame of every stored
situation and adds one term to its sum: one stored frame read per situation per update,
instead of all m. The sum only grows. Divided by the current length it is a valid bound,
because the terms it leaves out, those of the last `window` frames, are not negative.

## An update

For a query one or more frames longer than the last one:

1. Update the envelope of the query frames the new frames reach, and add the newly final
   terms to every stored situation's sum.
2. Grow the tables in use. Their exact distances give the k-th distance so far, the
   threshold. Bring back the set-aside tables whose bounds are now at most it.
3. Find the situations not scored yet whose sum of final terms, divided by the length, is
   at most the threshold (one compiled pass over the index).
4. Give those the rest of `FeatureIndex`'s bound, the terms of their last `window` frames,
   and keep the ones still at most the threshold.
5. Score those in increasing order of bound, starting their tables, and lower the
   threshold as better neighbours are found. Stop at the first bound above it.
6. Set aside the tables whose floor puts them out of reach.

The first query of a search does the same with nothing scored and nothing summed. It
bounds every stored situation by all its frames and scores the `2k` lowest bounds first for
a threshold, as `FeatureIndex` does.

A query that does not continue the last one starts a new search: another possession, a
shorter query, different features for the frames the last one had, or a query stored in
another row of the index. The same query again returns the last answer.

## Why the answer is exact

At every length a situation is in one of three groups. A situation whose table is in use has
its exact distance. Any other situation has, at the time it was last considered, a bound
above the threshold, and that threshold is never below the final k-th distance. For a
situation without a table the bound is the final-terms sum (step 3) or the whole of
`FeatureIndex`'s bound (step 4); for a set-aside table it is its floor or its final-terms
sum, over the length. Each is at most the exact distance. So the situation's distance is
above the k-th neighbour's, and it can neither enter the answer nor change the order of
ties. The answer is the k best of the tables in use, ties broken by key as in
`FeatureIndex`, and so it is `FeatureIndex`'s answer.

Floating point: the final terms come from the same bound kernels as `FeatureIndex`'s
(`grouped_cost_lower_bounds`, `variable_weight_lower_bounds`), each already scaled down by
`SAFETY_FACTOR` (1 - 1e-9). The sums add the same terms in a different order and grouping,
which moves them by far less than that factor, as in
[lower_bounds.md](lower_bounds.md).

`tests/nearest_neighbor_retrieval_algorithms/test_growing_search.py` checks the answer
against a fresh `prefix(m).search` at every length, for `ball`, `multi_agent` and
`interaction`. It also checks other starting lengths, jumps of several frames, restarts, a
query stored in the index, the mirror image, tables set aside and brought back, both ways
of computing step 4, and threads. The benchmark checks it against an exhaustive search at
10^4-10^6.

## What it costs

- **Memory:** per version, one float per stored situation for the sum (16 MB at 10^6 with
  the mirror image), plus 21 cells per situation scored, in use or set aside. Tables are
  kept until the search starts again, so their number only grows.
- **Per update:** one frame of every stored situation is read for its final term, and the
  test of step 3 reads one or two floats per situation. Everything else scales with the
  tables in use and the situations near the threshold, not with the index.
- **The first query:** more than a fresh search, because it sums every stored situation's
  final terms as well as bounding it. For `interaction` it uses the exact variable-weight
  bound for every situation from the start, where `FeatureIndex` first uses the cheap
  always-active one and the exact one only for what that keeps.
- **Small calls run on one thread:** a kernel call over fewer than 1,024 situations runs on
  one thread, because starting the threads would take longer. Step 4 gathers the last
  `window` frames of the situations it bounds when they are at most 1/16 of the index,
  and otherwise bounds every situation in place. Neither choice changes a value.

`end_state` is not grown. It compares one state, the one after the query's last frame,
with each situation's state after as many frames (`StateIndex`, D32). A new frame replaces
that state rather than extending a sequence, and a fresh search already takes 10-14 ms at
10^6.
