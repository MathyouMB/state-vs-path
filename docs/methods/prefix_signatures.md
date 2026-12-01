# Prefix signatures: a tree ordered for queries that are only a prefix so far

Code: `src/nearest_neighbor_retrieval_algorithms/prefix_signature_index.py`
(`PrefixSignatureIndex`, `prefix_signatures`). Decision: D37.

## Why

The research program's P4-b asks for "cluster-based and prefix-signature indexing (coarse
zone-sequence signatures so a growing prefix maps to a stable, refinable candidate set)".
The live search's queries are prefixes: a possession's first 1 to 5 s, compared with every
stored situation's first as many frames (D19, D35).

`ClusteredFeatureIndex` ([clustered_index.md](clustered_index.md)) already skips boxes of
similar situations, but it puts the situations in order by 16 frames spread evenly over the
whole 5 s. Later frames are usually the most spread out, since possessions drift apart as
they go on, so most of its splits fall on them. A 1 s query reads only the first 25 frames,
on which those boxes are wide, so it skips little. In the prototype below, the clustered
index was hardly faster than the flat one for prefixes of 1 to 4 s.

## The signature

A situation's prefix signature is its features averaged over blocks of 0.4 s (10 frames, the
default DTW window): per block, the mean of each column the bound reads, scaled as the
clustered index scales it (its term's weight per column). Each block is also scaled by the
square root of its share of query lengths: of the lengths 1 to n frames, the share that
include the block's first frame (1 for the first block, about 0.04 for the last of 5 s).

`similarity_order` splits each run of situations at the median of its most spread-out
column. On signatures, a column's variance is its spread times its block's share, so a
block counts in proportion to how many queries read it. The top splits fall mostly on the
first blocks. Situations that start alike are then stored together, and deeper splits
refine them on later blocks: a growing prefix narrows to boxes that the earlier blocks
already chose, which is the program's "stable, refinable candidate set". The coarse zones
are the cells of these median splits, adapted to the data rather than fixed in advance.

## Exactness

The order is the only change. The boxes, their bounds and the search are
`ClusteredFeatureIndex`'s, which is exact for any order: a box's bound is at most the bound
of every situation in it. So `search` returns exactly what `FeatureIndex.search` returns,
for prefixes too, and the tests and the benchmark's exhaustive checks confirm it.

## Prototype

Before choosing this order, four orders were compared on the same index of 10^5 situations
(`multi_agent`, 20 Google Research Football possessions, k = 20, 12 threads, M4 Max). The
median latency in ms per query length, with the share of situations each search bounds
individually (0.3-0.7% for every tree, against 100% for the flat index):

| order | 1 s | 2 s | 3 s | 4 s | 5 s |
|---|---|---|---|---|---|
| flat `FeatureIndex` | 8.1 | 14.4 | 20.2 | 27.8 | 33.8 |
| `ClusteredFeatureIndex` (16 evenly spaced frames) | 8.8 | 13.6 | 21.4 | 28.5 | 26.0 |
| 0.4 s blocks, weighted by share (the signature) | 7.2 | 10.4 | 14.3 | 17.2 | 19.8 |
| 0.4 s blocks, one split per block in turn | 8.5 | 12.6 | 16.1 | 19.6 | 20.7 |
| 0.4 s blocks, two splits per block in turn | 7.4 | 10.6 | 13.8 | 19.0 | 21.1 |
| 16 frames bunched towards the start | 8.3 | 11.8 | 18.8 | 23.3 | 21.5 |
| ball zones per block, sorted lexicographically | 9.2 | 15.1 | 19.8 | 26.4 | 26.0 |

The weighted blocks were the fastest at every length. The literal reading of "zone
sequences", a fixed grid of pitch zones for the ball per block sorted lexicographically, was
the slowest of the trees: it ignores the team shape the distance also compares. In the
prototype a block's share counted lengths from 1 to 5 s; the index counts every length from
one frame.
