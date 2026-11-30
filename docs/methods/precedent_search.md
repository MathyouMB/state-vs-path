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
