# precedent_search

Precedent search for one moment of a match: the interface `stratalign search`,
`stratalign figure` and the live browser (`tools/live_browser`, P4-c, D19) share. Its corpus,
targets and forecasts are `situation_corpus`'s, the ones the experiments use. It does not import
the experiments (`evaluation`). Why it works this way: `docs/methods/precedent_search.md`.

- `live_match.py`: `LiveMatch(match).query_at(period, row)` cuts the possession in
  progress from its first frame to `row` (at most 5 s), oriented like the corpus
  situations, or says why there is nothing to search (no possession, under 1 s of it,
  ball not tracked). `LiveMatch.window(period, start_row, frames)` cuts the possession
  that starts at that row the same way, with the rest of it as the continuation, for
  `stratalign figure`.
- `search.py`: `PrecedentSearch` indexes the evaluation corpus once per distance
  (`ball`, `multi_agent`, `interaction`, `end_state`; about 18 s for all four datasets) and
  `search(query)` returns, per distance, the k nearest situations from other matches by
  their first as many frames (`FeatureIndex.prefix`, exact; for `end_state`, by their
  state after as many frames, `StateIndex.prefix`) and the forecasts their
  labels give (`situation_corpus.precedent_distribution`, shrunk toward the other matches' base
  rate). A search of the three DTW distances takes 8-20 ms, `end_state` about 2 ms more. `EvaluationCorpus.start_rows`
  gives each situation's first row within its period, so a precedent can be found in its
  match.
- `serialise.py`: `result_dict`, `query_dict` and `outcome_dict` turn the answer into
  JSON.
