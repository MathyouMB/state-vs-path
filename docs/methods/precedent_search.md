# Live precedent search

Code: `src/precedent_search/` (`LiveMatch` in `live_match.py`, `PrecedentSearch` in
`search.py`), used by
`stratalign search` (`src/cli/search.py`) and the live browser (`tools/live_browser`). D19
records the decision to build the P4-c demo this way.

**The query.** Watching a match, the current possession is the query.
`LiveMatch.query_at(period, row)` cuts it as far as the playhead: its first `frames` frames,
oriented so the team in possession attacks +x, exactly as the corpus situations are cut and
oriented (`evaluation.corpus`), and with the same ball-tracking check. While the possession
is younger than 5 s the query is a growing *prefix*; from 5 s on it is the whole 5 s
situation, and the forecast stops changing, because the evaluation forecasts what happens
*after* the first 5 s (D6). A test checks that a complete query is identical to the
possession's corpus situation. Nothing is searched in the first second of a possession
(`MIN_PREFIX_FRAMES`): a handful of frames matches almost anything.

**The search.** `PrecedentSearch` holds the evaluation corpus and one `FeatureIndex` per
distance (`ball`, `multi_agent`, `interaction`, `end_state`, with the evaluation's
settings). A query of `frames` frames is searched in `FeatureIndex.prefix(frames)`, so each
stored situation is compared by its first `frames` frames. `end_state`
compares one frame, the state at the end of the window, so its index (`StateIndex`) stores
each situation's state after every frame, and `prefix(frames)` compares the query's state
with every situation's state after its first `frames` frames (D32,
[end_state.md](end_state.md)). For `ball` this is exact (see
[feature_index.md](feature_index.md)): the precedents are the ones brute force over the
cut situations would find. For the other three it is exact except for a few situations
whose goalkeeper pick changes (below). As in the
evaluation, nothing comes from the query's own match unless asked for.

**Where prefixes are not exact.** The team shape (`team_shape_features`, used by
`multi_agent`, `interaction` and `end_state`) leaves out each team's goalkeeper, taken to be
the player with the lowest (attacking team) or highest (defending team) mean x over every
frame it is given. A stored situation picks its keepers over all 125 of its frames, the
same situation cut to its first `frames` frames over those alone. Where the two picks
differ, the stored prefix (for `end_state`, the stored state after `frames` frames) is not
the cut situation's, and the search is exact over the stored values but not over the cut
situations. The tests compare the prefix searches with brute force on cut situations, but
on synthetic situations whose keepers never change.

Measured on the evaluation corpus (all 50 matches, 5,831 situations), as a one-off check
at commit cb63216 on 2026-12-01:

| prefix | situations whose keeper pick changes |
|---|---|
| 25 frames (1 s, the shortest live query) | 100 |
| 50 frames (2 s) | 68 |
| 75 frames (3 s) | 39 |
| 100 frames (4 s) | 14 |
| 124 frames | 0 |

At each of these lengths the situations whose stored values differ from the cut
situations' are exactly these, under `multi_agent`, `interaction` and `end_state`, and
`ball`'s never differ. Over every live length (25 to 124 frames), 108 situations (1.9%)
change keeper at one length or more (Metrica 3 of 275, IDSSE 22 of 792, PFF 24 of 3,091,
SoccerTrack 59 of 1,673), 0.72% of the situation-length pairs.

The effect on the precedents: for each distance, 300 random corpus situations at each of
the five lengths (a different sample per distance) were cut to that length and searched
(k = 20, own match excluded) in the live index and in an index built from the cut
situations, which equals brute force over them:

| distance | queries with a different precedent (of 1,500) | precedents that differ (of 30,000) | same precedents, different order |
|---|---|---|---|
| `ball` | 0 | 0 | 0 |
| `multi_agent` | 27 | 28 | 79 |
| `interaction` | 20 | 20 | 52 |
| `end_state` | 19 | 19 | 51 |

Shorter prefixes are hit more often (`multi_agent`: 15, 6, 5, 1 and 0 queries at the five
lengths), and none at 124 frames. A complete 5 s query is compared with the situations'
own features, so complete queries are unaffected, and so is the evaluation, which compares
whole situations only. Whether to fix it is an open question (`decisions.md`).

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
