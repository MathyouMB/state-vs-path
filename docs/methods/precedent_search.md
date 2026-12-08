# Live precedent search

Code: `src/core/application/precedent_search/` (`LiveMatch` in `live_match.py`, `PrecedentSearch` in
`search.py`), used by
`stratalign search` (`src/adapters/driving/cli/search.py`) and the live browser (`src/adapters/driving/live_browser`). D19
records the decision to build the P4-c demo this way.

**The query.** Watching a match, the current possession is the query.
`LiveMatch.query_at(period, row)` cuts it as far as the playhead: its first `frames` frames,
oriented so the team in possession attacks +x, exactly as the corpus situations are cut and
oriented (`situation_corpus`), and with the same ball-tracking check. While the possession
is younger than 5 s the query is a growing *prefix*; from 5 s on it is the whole 5 s
situation, and the forecast stops changing, because the evaluation forecasts what happens
*after* the first 5 s (D6). A test checks that a complete query is identical to the
possession's corpus situation. Nothing is searched in the first second of a possession
(`MIN_PREFIX_FRAMES`): a handful of frames matches almost anything.

**The search.** `PrecedentSearch` holds the evaluation corpus and one `FeatureIndex` per
distance (`ball`, `multi_agent`, `interaction`, `end_state`, with the evaluation's
settings). A query of `frames` frames is searched in `FeatureIndex.prefix(frames)`, so each
stored situation is compared by its first `frames` frames. That is exact (see
[feature_index.md](feature_index.md)): the precedents are the ones brute force over the
cut situations would find, which a test checks for all four distances. `end_state`
compares one frame, the state at the end of the window, so its index (`StateIndex`) stores
each situation's state after every frame, and `prefix(frames)` compares the query's state
with every situation's state after its first `frames` frames (D32,
[end_state.md](end_state.md)). As in the
evaluation, nothing comes from the query's own match unless asked for.

**The forecast.** For each D6 target, the outcome shares among the k precedents, shrunk
toward the base rate of the other matches by one pseudo-observation
(`prediction.precedent_distribution`), exactly as the evaluation forecasts.

**What is faked.** Only the input: the "live" game is a recorded match replayed frame by
frame, standing in for streaming tracking from broadcast video (P1-a). There is no video, so
the program's video clips of each precedent are a pitch preview instead.

**Speed.** Indexing all four datasets (5,831 situations) takes about 18 s, almost all of it
loading the matches and computing the interaction features (5 s) and the end states after
every frame (6 s; 216 MB). A search under the three DTW distances then
takes 8-20 ms on an M4 Max with every core, so the browser can search again every time the
query grows. None of the remaining P4-b indexing (prefix signatures, clusters) is needed at
this size.

**Speed at scale (D35).** `stratalign benchmark --prefix-seconds 1 2 3 4 5 --queries-from
outputs/synthetic --threads 12` times the live search on corpora grown to 10^4, 10^5 and
10^6 situations with augmented variants (speed only, D15). The queries are 50 possessions
of Google Research Football games, which are never indexed, each cut to 1-5 s and searched
in the index's `prefix` (for `end_state`, its `StateIndex`'s); k = 20, one query at a time,
12 threads, Apple M4 Max. Records `outputs/benchmarks/2026-11-30_22-42-41_m4-max-ball-12t-grf-prefixes`,
`2026-11-30_22-35-06_m4-max-multi-agent-12t-grf-prefixes`,
`2026-11-30_22-46-11_m4-max-interaction-12t-grf-prefixes` and
`2026-11-30_23-12-39_m4-max-end-state-12t-grf-prefixes-all-sizes`, at commit 233f6e7 with
this change not yet committed. Every exhaustive check (3 queries per size and length, 180
in all) found exactly the neighbours brute force finds. Median latency at 10^6 situations,
95th percentile in brackets:

| query | `ball` | `multi_agent` | `interaction` | `end_state` |
|---|---|---|---|---|
| 1 s | 17 ms (27) | 48 ms (61) | 112 ms (233) | 14 ms (15) |
| 2 s | 24 ms (36) | 91 ms (113) | 283 ms (488) | 13 ms (14) |
| 3 s | 30 ms (37) | 153 ms (189) | 476 ms (805) | 10 ms (14) |
| 4 s | 37 ms (43) | 205 ms (263) | 753 ms (1,257) | 12 ms (15) |
| 5 s | 43 ms (53) | 263 ms (371) | 1,072 ms (2,041) | 12 ms (16) |

- **The program's target, under 1 s per query.** At 10^5 every distance meets it at every
  length (the slowest, `interaction` at 5 s, took 120 ms, 182 ms at the 95th percentile).
  At 10^6 `ball`, `multi_agent` and `end_state` meet it at every length (`multi_agent`'s
  slowest query took 688 ms). `interaction` meets it at the median up to 4 s and at the
  95th percentile up to 3 s, but not at 5 s.
- **A longer prefix costs more,** except under `end_state`. The bounds and the exact DTW
  compare every frame of the query, so from 1 s to 5 s at 10^6 a query takes 2.5 times as
  long under `ball`, 5.5 times under `multi_agent` and 9.5 times under `interaction`, the
  last two also scoring more candidates exactly (675 to 1,288, and 2,204 to 8,700).
  `end_state` compares one state whatever the length, so it stays at 10-14 ms. A live
  search is cheapest early in a possession.
- **GRF queries prune less than real ones** under `multi_agent` and `interaction`. Against
  the real 5 s queries of the earlier runs (records `2026-11-28_14-15-57`, `14-18-44` and
  `14-35-09`, commit 4f6be74, whose build times were within 3% of these; for `end_state`,
  `2026-11-30_21-21-03`), at 10^6 `multi_agent` scores 1,288 candidates exactly against 514
  (263 ms against 210 ms) and `interaction` 8,700 against 3,744 (1,072 ms against 556 ms).
  `ball` scores fewer (565 against 731; 43 ms against 47 ms) and `end_state` the same 40
  (12 ms against 13 ms). The likely reason, not measured, is that a GRF possession's 20th
  neighbour in a corpus grown from real situations is further away, so fewer bounds exceed
  it. Real queries cut to 1-4 s have not been timed at scale.
- **`end_state`'s live index is large.** `StateIndex` keeps every situation's state after
  each of its 125 frames, where the evaluation's index keeps only the last: 3.7 GB at 10^5
  (against 30 MB) and 37 GB at 10^6, which took 1,181 s to build. That fits in this
  machine's 64 GB; a larger corpus would need to keep the states of fewer lengths.
- **Time to run.** One build per size serves every length, so each run took 11-28% longer
  than a 5 s-only run with the same settings: 3.4 minutes (`ball`), 7.4 (`multi_agent`),
  22 (`interaction`) and 22 (`end_state`).

**Following a possession (D37).** The live search searches afresh at every frame. A
`GrowingSearch` ([growing_search.md](growing_search.md)) gives the same answers but updates
them as the possession grows, which `stratalign benchmark --growing` measures on the same
GRF possessions. At 10^6 situations an update takes a median of 3.2 ms under `ball`, 8.8
ms under `multi_agent` and 38 ms under `interaction`, against 24-1,072 ms for
the fresh searches above, and starting one takes 21, 63 and 284 ms. The
live browser and `stratalign search` do not use it yet: at the real corpus's size a fresh
search takes a few milliseconds.
