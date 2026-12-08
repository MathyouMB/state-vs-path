# Prefix signatures: a tree ordered for queries that are only a prefix so far

Code: `src/core/domain/nearest_neighbor_retrieval_algorithms/prefix_signature_index.py`
(`PrefixSignatureIndex`, `prefix_signatures`). Decision: D38.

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

## Measured

`stratalign benchmark --index signatures --prefix-seconds 1 2 3 4 5 --queries-from
outputs/synthetic --threads 12`, the same with `--index clustered`, and D35's flat runs: the
same 50 Google Research Football possessions cut to 1 to 5 s, corpora of 10^4, 10^5 and 10^6
situations grown with augmented variants (speed only, D15), k = 20, 12 threads, Apple M4
Max. Every exhaustive check (3 possessions per size and length) was exact. Records:
`outputs/benchmarks/2026-12-01_14-08-20_m4-max-multi-agent-12t-grf-prefixes-signatures-dd518ae`,
`14-15-57_…multi-agent…-clustered-dd518ae` and `14-23-32_…interaction…-signatures-dd518ae`.

**The runs did not all see the same corpus.** While they ran, the prepared corpus was being
rebuilt with PFF's other 33 matches (D36), so the real situations each run grew its corpora
from differ: 5,831 for the signature index under `multi_agent`, as in D35's flat runs; 6,221
for the clustered index under `multi_agent`; and 7,133 for the signature index under
`interaction`. Only the first is like for like with the flat runs. The others compare
corpora of the same sizes grown from different real situations, so their differences are
indications, not measurements. All three indexes are to be measured again on the 83-match
corpus. The prototype above compared its orders on one index and is not affected.

Median latency, 95th percentile in brackets (the real situations each corpus was grown from
in the header):

| `multi_agent` | flat (5,831) | clustered (6,221) | signatures (5,831) |
|---|---|---|---|
| 1 s at 10^5 | 6.6 ms (8) | 8.6 ms (11) | 6.4 ms (9) |
| 3 s at 10^5 | 17 ms (21) | 19 ms (22) | 14 ms (18) |
| 5 s at 10^5 | 27 ms (39) | 25 ms (41) | 20 ms (31) |
| 1 s at 10^6 | 48 ms (61) | 15 ms (25) | 14 ms (38) |
| 2 s at 10^6 | 91 ms (113) | 27 ms (45) | 22 ms (47) |
| 3 s at 10^6 | 153 ms (189) | 40 ms (69) | 34 ms (62) |
| 4 s at 10^6 | 205 ms (263) | 55 ms (102) | 49 ms (100) |
| 5 s at 10^6 | 263 ms (371) | 55 ms (127) | 56 ms (134) |

| `interaction` | flat (5,831) | signatures (7,133) |
|---|---|---|
| 1 s at 10^6 | 112 ms (233) | 49 ms (93) |
| 2 s at 10^6 | 283 ms (488) | 136 ms (266) |
| 3 s at 10^6 | 476 ms (805) | 265 ms (466) |
| 4 s at 10^6 | 753 ms (1,257) | 465 ms (834) |
| 5 s at 10^6 | 1,072 ms (2,041) | 646 ms (1,431) |

- **At 10^6 the signature tree is 3.4-4.7 times faster than the flat index under
  `multi_agent`**, on the same corpus, for every prefix from 1 to 5 s. D35 timed prefixes on
  the flat index only.
- **Against the clustered index's order** (on a slightly different corpus), the signature
  tree took 9-17% less time for 1-4 s at 10^6 and 26-29% less at 10^5, as in the
  prototype, where it was the only tree faster than the flat index for 1-4 s. At 5 s, at
  10^6, the two were equal.
- **Under `interaction`** (on a corpus grown from 7,133 real situations), the signature tree
  took 49-646 ms at 10^6, 1.6-2.3 times less than the flat runs: its 5 s query would meet
  the 1 s target at the median, though not at the 95th percentile (1.43 s).
- **Small corpora are better searched flat.** At 10^4 both trees were slower than the flat
  index, and so was the signature tree at 10^5 under `interaction`: their overhead (a
  kernel call per level and batch, scattered reads) outweighs what they skip.
  `interaction`'s boxes are bounded on its always-active terms only, so they skip less: 3-11%
  of the situations were bounded one by one at 10^6, against 0.1% under `multi_agent`.
- **Memory:** a tree keeps a second, blocked copy of the features, 2.1 times the flat
  index's memory (27.9 against 13.0 GB under `multi_agent` at 10^6); ordering and boxing
  add 5-8% to the build.

**Not measured:** the clustered index under `interaction`, and both trees under `ball`. Those
runs fell while another long job loaded the machine (a load average of about 20 on 16
cores), so their timings are not usable. The interrupted run's record,
`2026-12-01_14-46-26_…interaction…-clustered-dd518ae`, is incomplete and should be ignored.

The growing search (D37, `docs/methods/growing_search.md`) answers the same live queries by
updating its answer each frame, on the flat index. Its updates (9 ms at 10^6 under
`multi_agent`) are faster than a fresh search on any tree, but its start (63 ms) is slower
than the signature index's 1 s query (14 ms). Starting a growing search from a tree of
signatures is not done.
