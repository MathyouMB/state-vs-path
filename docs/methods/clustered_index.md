# Exact k-NN over a tree of boxes

Code: `src/core/domain/nearest_neighbor_retrieval_algorithms/clustered_index.py` (`ClusteredFeatureIndex`),
`src/core/domain/distance_similarity_functions/dtw/lower_bounds.py` (`box_lower_bounds`).

## Why

`FeatureIndex` bounds every stored situation on every query (`feature_index.md`, step 1).
At 10^6 situations that pass reads the whole index, 13 GB for `multi_agent`, and it is
most of a query's time: about 190 ms of 210 ms on 12 threads (M4 Max). The pass is limited by
memory bandwidth, so faster arithmetic cannot shorten it much. The only way to make it much
cheaper is to read less, and that is what the tree of boxes does.

## The bound on a box

A box is, per frame j and feature f, the min `L[j, f]` and max `U[j, f]` over a set of
situations. For any situation c in the box, `L <= c <= U`, so its gap to the query's
envelope `[lo, hi]` (`lower_bounds.md`) is at least the box's gap

    max(L - hi, lo - U, 0) <= max(c - hi, lo - c, 0).

`box_lower_bounds` runs the LB_Keogh computation of `grouped_cost_lower_bounds` on the box
gaps, with the same operations in the same order. Every later step is monotone in the gaps
and rounding is monotone, so the box's bound is at most the bound of every situation inside
it, exactly and not only approximately. A box of one situation (`L = U = c`) has exactly that
situation's bound; the tests check both. The mirror image (D29) is handled the same way as in
`FeatureIndex`: the box gets the smaller bound of the two query versions. For `interaction`, the
boxes are bounded on the always-active terms and scaled as `always_active_lower_bounds` does
(`weighted_mean_bounds.md`). A NaN in a box's situations gives the box a bound of -inf, so it is
always opened.

## The tree

`similarity_order` puts similar situations next to each other. It is a k-d split of a coarse
summary: 16 evenly spaced frames of the bounded columns, each scaled by its term's weight per
column. Each run is split at the median of its most spread-out column. The split points are
multiples of the box sizes, so every box covers exactly one subtree. The boxes cover runs of 16
situations, then runs of 8 boxes, and so on up to at most 8 boxes at the top
(`DEFAULT_LEAF_SIZE`, `DEFAULT_FANOUT`). Any order and any tree shape is exact; the order and
shape only change how much is skipped. `PrefixSignatureIndex` orders the same tree by 0.4 s
blocks weighted towards the start instead, for queries that are only a prefix so far
([prefix_signatures.md](prefix_signatures.md), D38).

## The search

1. Walk down from the top, always taking the box with the smallest bound, to the 8 smallest
   boxes with the smallest bounds. Bound their situations and score them as `FeatureIndex`
   does (the `2k` best by bound first, then the rest in bound order). This gives a first
   threshold, the k-th distance so far.
2. Go down the tree one level at a time, keeping only the boxes whose bound is at most the
   threshold.
3. Open the smallest boxes that are left in increasing order of bound, in batches that double
   in size (8, 16, 32, ...). Each batch's situations are bounded and scored as in step 1, and
   the threshold drops as better neighbours are found. Stop once the next box's bound is above
   the threshold.

Exactness is `FeatureIndex`'s argument with boxes added. A situation that is never scored has
its own bound, or an enclosing box's bound, above the threshold at the time it was skipped.
That threshold only falls, and it is never below the final k-th distance, so the situation's
distance is strictly larger than the k-th neighbour's. It can neither enter the result nor
change the order of ties.

## Memory layout

The search reads only a few situations from each box it opens, scattered across the index. In
`FeatureIndex`'s (frames, features, situations) layout one situation's 1,625 values (125
frames x 13 `multi_agent` features) sit on 1,625 different cache lines, so these reads are
limited by memory latency (about 8 us per situation, against about 1 us when the values are
contiguous). The tree therefore stores each level in blocks, (blocks, frames, features,
width), with one block per parent box (`lower_bounds.blocked`). This includes the situations
themselves, so the index keeps a second copy of the features: a little over twice
`FeatureIndex`'s memory. The exact scores still read `FeatureIndex`'s array.

## How much a tree of boxes can skip

The boxes are loose. A box over many situations, in 1,625 dimensions, is wide in some dimension
almost always. Even with the final k-th distance as the threshold (the best case, from 10 real
queries, `multi_agent`, boxes of 4 then 4 per box), the fraction of boxes that cannot be skipped
grows quickly with box size:

| situations per box | 10^5 corpus | 10^6 corpus |
|---|---|---|
| 1 | 0.17% | 0.09% |
| 4 | 2.6% | 0.48% |
| 16 | 12.6% | 2.0% |
| 64 | 29.5% | 7.6% |
| 256 | 46.3% | 20.9% |
| 1,024 | 63.2% | 36.7% |

So the upper levels skip little and the gain comes from the small boxes near the bottom. The gain
also grows with the corpus: the denser the corpus, the tighter its boxes. At 10^6 the best case
bounds about 20,000 boxes and situations per query, compared with 10^6 for `FeatureIndex`.

The augmented corpus is denser than real data would be (D15, D29): a variant stays close to its
source. That makes boxes tighter than they would be on 10^6 real situations, so report this
alongside any speed-up from this index.

## Measured

`stratalign benchmark --method multi_agent --threads 12 --index clustered`, Apple M4 Max, k = 20,
50 queries, each excluding its own match. Every exhaustive check was identical.

The flat run for comparison is the D29 benchmark (`--index flat`, same settings).

| situations | flat median ms | clustered median ms | flat bound ms | clustered bound ms | scored, flat / clustered | memory, flat / clustered |
|---|---|---|---|---|---|---|
| 10^4 | 7.5 | 8.3 | 5.5 | 3.9 | 61 / 101 | 0.13 / 0.28 GB |
| 10^5 | 26.7 | 14.5 | 23.3 | 8.5 | 120 / 202 | 1.3 / 2.8 GB |
| 10^6 | 210.0 | 39.7 | 191.6 | 29.0 | 514 / 681 | 13.0 / 27.9 GB |

At 10^6 a query is 5.3 times faster, and the bounding step 6.6 times. That is well short of the
best case above, for three reasons. The first threshold, from 8 boxes, is looser than the final
one, so more of the upper levels are opened. Each level and batch is a separate kernel call. And
the search scores more situations than `FeatureIndex` (681 against 514), because it cannot sort
every candidate by bound before scoring. At 10^4 the tree's overhead outweighs what it skips.
