# Searching a possession as it grows

Code: `src/core/domain/nearest_neighbor_retrieval_algorithms/growing_search.py` (`GrowingSearch`),
`src/core/domain/distance_similarity_functions/dtw/growing.py` (`grow_tables`). Decision: D37.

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
`tests/core/domain/distance_similarity_functions/dtw/test_growing.py` checks it at every length, for
every kind of cost term, with flags, and for windows from 0 to longer than the query.

A frame therefore costs a situation already scored 21 cells, where scoring it afresh at m
frames costs about 21 m.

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
2. Grow the tables of the situations scored so far. Their exact distances give the k-th
   distance so far, the threshold.
3. Find the situations not scored yet whose sum of final terms, divided by the length, is
   at most the threshold (one compiled pass over the index).
4. Give those the rest of `FeatureIndex`'s bound, the terms of their last `window` frames,
   and keep the ones still at most the threshold.
5. Score those in increasing order of bound, starting their tables, and lower the
   threshold as better neighbours are found. Stop at the first bound above it.

The first query of a search does the same with nothing scored and nothing summed. It
bounds every stored situation by all its frames and scores the `2k` lowest bounds first for
a threshold, as `FeatureIndex` does.

A query that does not continue the last one starts a new search: another possession, a
shorter query, different features for the frames the last one had, or a query stored in
another row of the index. The same query again returns the last answer.

## Why the answer is exact

At every length a situation is in one of two groups. A situation with a table has its exact
distance. A situation without one has, at the time it was last considered, a bound above
the threshold, and that threshold is never below the final k-th distance. The bound is the
final-terms sum (step 3) or the whole of `FeatureIndex`'s bound (step 4), both at most the
exact distance. So the situation's distance is above the k-th neighbour's, and it can
neither enter the answer nor change the order of ties. The answer is the k best of the
situations with a table, ties broken by key as in `FeatureIndex`, and so it is
`FeatureIndex`'s answer.

Floating point: the final terms come from the same bound kernels as `FeatureIndex`'s
(`grouped_cost_lower_bounds`, `variable_weight_lower_bounds`), each already scaled down by
`SAFETY_FACTOR` (1 - 1e-9). The sums add the same terms in a different order and grouping,
which moves them by far less than that factor, as in
[lower_bounds.md](lower_bounds.md).

`tests/core/domain/nearest_neighbor_retrieval_algorithms/test_growing_search.py` checks the answer
against a fresh `prefix(m).search` at every length, for `ball`, `multi_agent` and
`interaction`. It also checks other starting lengths, jumps of several frames, restarts, a
query stored in the index, the mirror image, both ways of computing step 4, and threads.
The benchmark checks it against an exhaustive search at 10^4-10^6.

## What it costs

- **Memory:** per version, one float per stored situation for the sum (16 MB at 10^6 with
  the mirror image), plus 21 cells per situation scored. Scored situations keep their
  tables until the search starts again, so the scored set only grows.
- **Per update:** one frame of every stored situation is read for its final term, and the
  test of step 3 reads one or two floats per situation. Everything else scales with the
  situations scored or near the threshold, not with the index.
- **The first query:** more than a fresh search, because it keeps every stored situation's
  final terms apart from the rest of its bound. It builds the whole bound for every
  situation in one pass and scores from it, as `FeatureIndex` does. For `interaction` it uses the exact variable-weight
  bound for every situation from the start, where `FeatureIndex` first uses the cheap
  always-active one and the exact one only for what that keeps.
- **Small calls run on one thread:** a kernel call over fewer than 1,024 situations runs on
  one thread, because starting the threads would take longer. Step 4 gathers the last
  `window` frames of the situations it bounds when they are at most 1/16 of the index,
  and otherwise bounds every situation in place. Neither choice changes a value.

## Measured

`stratalign benchmark --prefix-seconds 1 2 3 4 5 --growing --queries-from outputs/synthetic
--threads 12`: the same 50 Google Research Football possessions as D35's fresh searches,
each followed a frame at a time from 1 s to 5 s (101 updates), against corpora of 10^4,
10^5 and 10^6 situations grown with augmented variants (speed only, D15) of the same 5,831
real situations as D35's (the 50 matches before D36 added PFF's other 33); k = 20, 12
threads, Apple M4 Max. Every exhaustive check (3 possessions per size and length, 135 in
all) found exactly the neighbours brute force finds. Records:
`outputs/benchmarks/2026-12-01_12-55-49_m4-max-ball-12t-grf-growing-db0892f`,
`12-59-36_m4-max-multi-agent-12t-grf-growing-db0892f` and
`13-42-05_m4-max-interaction-12t-grf-growing-a238e35` (the same code; a first run of
`interaction` at db0892f, `13-07-42_…`, was slowed by the machine swapping and is not
used).

Median latency at 10^6 situations, 95th percentile in brackets, against a fresh search of
the same length (D35's records). For the growing search the 1 s row is its start, a fresh
search that also keeps what the next frames need, and the later rows are updates:

| query | `ball` fresh | growing | `multi_agent` fresh | growing | `interaction` fresh | growing |
|---|---|---|---|---|---|---|
| 1 s | 17 ms (27) | 21 ms (34) | 48 ms (61) | 63 ms (93) | 112 ms (233) | 284 ms (407) |
| 2 s | 24 ms (36) | 3.3 ms (5.8) | 91 ms (113) | 8.3 ms (17) | 283 ms (488) | 31 ms (73) |
| 3 s | 30 ms (37) | 3.0 ms (4.9) | 153 ms (189) | 9.0 ms (19) | 476 ms (805) | 42 ms (119) |
| 4 s | 37 ms (43) | 3.1 ms (4.4) | 205 ms (263) | 8.6 ms (25) | 753 ms (1,257) | 45 ms (123) |
| 5 s | 43 ms (53) | 3.1 ms (5.1) | 263 ms (371) | 9.6 ms (30) | 1,072 ms (2,041) | 52 ms (125) |

Every update after the start, at each size (5,000 per size):

| distance | situations | median | 95th pct. | 99th pct. | max | over 40 ms | whole possession |
|---|---|---|---|---|---|---|---|
| `ball` | 10^4 | 0.7 ms | 1.1 ms | 1.4 ms | 6 ms | 0% | 0.08 s |
| `ball` | 10^5 | 1.2 ms | 1.9 ms | 2.3 ms | 9 ms | 0% | 0.12 s |
| `ball` | 10^6 | 3.2 ms | 5.2 ms | 8.4 ms | 18 ms | 0% | 0.34 s |
| `multi_agent` | 10^4 | 1.3 ms | 1.9 ms | 2.5 ms | 8 ms | 0% | 0.13 s |
| `multi_agent` | 10^5 | 2.0 ms | 3.7 ms | 10.5 ms | 38 ms | 0% | 0.21 s |
| `multi_agent` | 10^6 | 8.8 ms | 24 ms | 75 ms | 402 ms | 3.0% | 1.04 s |
| `interaction` | 10^4 | 4.4 ms | 5.9 ms | 7.7 ms | 24 ms | 0% | 0.46 s |
| `interaction` | 10^5 | 9.1 ms | 22 ms | 36 ms | 66 ms | 0.5% | 1.05 s |
| `interaction` | 10^6 | 38 ms | 114 ms | 218 ms | 485 ms | 47% | 4.81 s |

- **An update costs a fraction of a fresh search, and hardly more as the possession goes
  on.** At 10^6 it is 7-14 times faster than a fresh search of the same length under
  `ball`, 11-27 times under `multi_agent` and 9-20 times under `interaction`. A
  fresh search reads every frame of every situation so far; an update reads one frame of
  each and grows the tables it keeps.
- **It keeps up with play.** A frame arrives every 40 ms. At 10^6 every `ball` update and
  97% of `multi_agent` updates take less than that; under `interaction` the median
  update (38 ms) just does, but 47% of updates do not.
- **The start costs more than a fresh search,** 1.2-1.3 times under `ball` and
  `multi_agent` and 2.5 times under `interaction` at 10^6, because it keeps
  each situation's complete terms apart from the rest of its bound. It happens once per
  possession.
- **The slowest updates are a few possessions far from every stored situation.** Under
  `multi_agent` at 10^6, one possession (query 7 of the 50) keeps about 100,000 tables by
  2-3 s, and its updates take 0.1-0.4 s: its k-th distance lies among the bulk of the
  distances, so few situations can be ruled out. A fresh search scores as many for it (688
  ms at 5 s in D35).
- **The tables kept are few.** At 5 s a search holds a median of 3,918 tables under
  `ball`, 2,898 under `multi_agent` and 13,446 under `interaction` at 10^6, 21 cells per
  version each: at most a few MB.

## Tried, and not kept

**Setting tables aside.** A table's smallest edge cell, its floor, bounds its cumulative
cost at every later length, since every later cell adds a non-negative cost to one of them.
So a table whose floor kept it above the k-th distance for another window of frames was set
aside, not grown, and caught up on the frames it had missed when its floor or its
final-terms sum let it back in. The answers stayed exact, but it did not make updates
faster: compare the records `outputs/benchmarks/2026-12-01_12-12-25_…-42a16ab`,
`12-16-30_…-42a16ab` and `12-25-03_…-42a16ab` (with it) with `11-22-30_…`, `11-26-22_…` and
`11-34-31_…` (commit 04f7291, without it; the second is marked as having uncommitted
changes, which were to the docs only), all on the same 50 GRF possessions, 12 threads, M4
Max.
At 10^6 the median update went from 3.2 to 3.9 ms under `ball` and from 9.1 to 10.1 ms
under `multi_agent`, and stayed at 40-42 ms under `interaction`; the 99th percentiles did
not fall either. The slowest updates belong to possessions far from every stored
situation, whose k-th distance lies among the bulk of the distances: few tables are clearly
above it, so few could be set aside, and a fresh search scores as many for them.

**A cheaper first bound for `interaction`.** Bounding every situation first with the cheap
always-active bound, as `FeatureIndex` does, made the first query faster, but either the
complete terms it kept were looser, which made the next updates slower (at 10^5 the second
update scored 1,851 new tables instead of 21), or the exact bound it then needed for what
the cheap one kept read every frame of those situations, which cost more than it saved
(49 ms against 33 ms at 10^5).

`end_state` is not grown. It compares one state, the one after the query's last frame,
with each situation's state after as many frames (`StateIndex`, D32). A new frame replaces
that state rather than extending a sequence, and a fresh search already takes 10-14 ms at
10^6.
