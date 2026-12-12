# situation_corpus

From whole matches to situations that can be searched and forecast. The experiments
(`evaluation`) and the live search (`precedent_search`) both start here, so they always see the
same situations, outcomes and forecasts.

- `corpus.py`: `EvaluationCorpus`, every evaluable situation with its labels and possessing
  team, plus a count of the situations left out and why. `build_corpus` builds it from matches:
  segment the possessions (`segmentation`), cut the situations, orient them
  (`pitch_orientation`) and label what happened next. `load_corpus` builds it from the prepared
  matches of a `MatchStore` (`match_ports`). Both take `situation_seconds`, how much of each
  possession's start is a situation (default 5 s, D40). `without_dataset` drops one dataset's
  matches, and `only_matches` keeps only the given ones. `CORPUS_DATASETS` names the datasets of the corpus, in order (D9).
- `outcome_targets.py`: the three D6 targets (`next_action`, `possession_end`, `final_third`) as
  `Target`s, and `held_out_base_rate`, a target's base rate without one match.
- `prediction.py`: the forecasts, with no other project imports. The base rate is
  add-one-smoothed class frequencies of the training matches. A precedent forecast is the k
  neighbours' outcome frequencies, shrunk toward that base rate by `prior_strength`
  pseudo-observations. The protocol's defaults (D6) are defined here: `PRIMARY_K` = 20
  neighbours and `DEFAULT_PRIOR_STRENGTH` = 1. The evaluation and the live search use both, and
  the speed benchmark searches for `PRIMARY_K` neighbours.

Outcome labels come from `segmentation.outcomes`.
