# End-state DTW and the end-state hybrid: features or temporal alignment?

Code: `src/core/domain/distance_similarity_functions/end_state_dtw.py` (`EndStateDTWDistance`,
`EndStateHybridDistance`), `src/core/application/evaluation/end_state_folds.py` (the per-fold
fits). Evaluation methods: `end_state_per_fold`, `end_state_dtw`, `end_state_hybrid` (D46).

## The question

`end_state` beats every DTW distance (`end_state.md`), but it differs from them in two ways at
once. It has richer features (37 of them, against 2 for `ball` and 13 for `multi_agent`), and
it compares only the last 0.2 s instead of aligning the whole 5 s window in time. Which of the
two makes the difference? The three methods here separate them:

| comparison | the one thing that differs |
|---|---|
| `multi_agent` against `ball` | player context |
| `interaction` against `multi_agent` | player interactions |
| **`end_state_dtw` against `end_state_per_fold`** | **temporal alignment, on identical features** |
| `end_state_hybrid` against `end_state_per_fold` | the path, added to the end state |
| `end_state_hybrid` against `end_state_dtw` | the end state, added to the path |
| `end_state_per_fold` against `end_state` | scales fitted per fold instead of on all 83 matches |

The main comparison is the third: if `end_state` still wins when both use the same features,
temporal alignment is not what predicts the outcome.

This tests what predicts the outcome, not whether a distance finds *tactically* similar
situations. That would need a separate evaluation of retrieval quality.

## The methods

**`end_state_per_fold`** is `end_state` (`EndStateDistance`), unchanged except that its scales
and undefined carrier values are fitted on the fold's training matches (below).

**`end_state_dtw`** computes the end state after every frame of the window:
`end_state_trajectory` row t is the end state of the situation's first t + 1 frames, which is
exactly what `end_state` would give for a situation cut there. Each state averages 5 frames
(0.2 s) and its velocities look 5 frames back, so the first state is at frame 10. A 5 s
situation (125 frames) therefore has a sequence of 116 states. Each state is scaled like
`end_state`'s, and the two sequences are compared under the banded DTW of the other distances:
the same Sakoe-Chiba band (10 frames, 0.4 s), the same normalisation (the path cost divided by
the number of frames), the same kernel (`dtw/banded.py`), with one `norm` cost term, the
Euclidean distance between two scaled states. So the frame cost of the DTW is exactly
`end_state`'s distance between two states, and the last cell of the DTW table compares the two
end states. The DTW is mirror-invariant like the others (D29): the query and its mirror image
are both compared, and the smaller distance is kept. It has a lower bound (`lower_bounds.py`
supports `norm` terms), so the cascade and the feature index prune it exactly.

**`end_state_hybrid`** adds the two:

    d = w * end_state(a, b) / s_end + (1 - w) * end_state_dtw(a, b) / s_dtw

`s_end` and `s_dtw` are each part's median over the validation pairs (below), so both parts are
about 1 for a typical pair and the weight `w` means the same whatever the scales. The end state
is the last row of the DTW's sequence, so both parts come from the same scaled features, and
the end-state part is computed by the same kernel and arithmetic as `end_state` (tested: with
`w = 1` the values equal `end_state`'s exactly, with `w = 0` they equal `end_state_dtw`'s). For
the mirror image, the hybrid distance is computed for the query and for its mirror image as a
whole, and the smaller is kept. Its lower bound is the exact end-state part plus the DTW part's
lower bound.

## No leakage from the held-out match

All three are refitted for each held-out match, on the other matches only
(`protocol.per_fold_rankings`, as play2vec is):

- **Scales and undefined values.** Each fold fits `end_state`'s scales (standard deviations, to
  two significant figures) and the undefined carrier values (means) on the end states of its
  training situations (`fold_scaling`, which is `fit_scales` on those situations only), and
  scales the held-out match with them. A test replaces the held-out match's tracking and checks
  that the fold's scaling does not change.
- **The hybrid's weight and spreads.** Each fold draws 1,000 of its training situations (numpy
  `default_rng(0)` over the training situations sorted by key) as validation queries. Each is
  forecast from its k = 20 nearest training situations of *other* training matches, with the
  protocol's rule (the neighbours' outcome frequencies, shrunk by one pseudo-observation toward
  the base rate of those other training matches). Every weight in 0, 0.1, ..., 1 is scored by the
  mean Brier score over the three targets, and the lowest wins (ties to the smaller weight). The
  spreads are the medians of each part over all validation pairs. Nothing of the held-out match is
  read; a test flips its labels and checks that the fit does not change, and that flipping a
  training match's labels does.
- **What each fold fitted** is saved in `fold_parameters.csv`: every scale and undefined value,
  and for the hybrid the weight, the two spreads and each weight's validation score.

`end_state` itself keeps its scales fitted on all 83 matches (no labels, D36), so its recorded
results do not change. `end_state_per_fold` against `end_state` shows what that leak is worth.

## Assumptions and choices

- **Same protocol as every method (D6):** leave one match out, k = 20 (k in 5, 10, 20, 40 as a
  sensitivity check), prior strength 1, the same situations, targets and paired bootstrap.
- **The DTW's settings are the other DTW distances'**, not tuned: the 0.4 s band and the path cost
  divided by the frames. Nothing was tried on the test matches.
- **The hybrid's validation uses k = 20 and prior strength 1** whatever `--k` is given, and all
  three targets. It reads the training matches' labels, which D31 does not allow a pure distance;
  D46 records this, and whether to count the hybrid as a supervised baseline is an open question.
- **1,000 validation queries per fold**, not all of them: every fold scores each validation query
  against every training situation, so all of them (about 9,000 per fold) would take about nine
  times as long. The draw makes the weight noisier; the folds' choices and validation curves show
  how much.
- **States, not frames.** The DTW compares the end state after each frame, which averages the last
  0.2 s and so is smoother than the raw frame. That is what makes its features identical to
  `end_state`'s, which is the point of the comparison.
- **The speed benchmark** uses `end_state`'s scales fitted on all 83 matches (`CORPUS_SCALING`) for
  both new methods, and the hybrid's weight and spreads fixed at the median over the evaluation's
  folds (`speed.HYBRID_WEIGHTING`). These change which candidates are pruned, not the work per
  candidate. Augmented situations are for speed only (D15).

## Results

`stratalign evaluate`, all 83 matches (9,088 situations), record
`outputs/evaluations/2026-12-11_02-00-56_end-state-temporal-ablation` (base 2dacca6 with this
work uncommitted; the diff is saved beside it as `worktree.patch`; 14 workers, `--retriever
cascade`, without the interaction ablations). `stratalign report` made the tables and figures
(`report/` in the record). k = 20, Brier / log-loss, best first:

| method | next action | possession end | final third | mean Brier gain | vs ball, Brier |
|---|---|---|---|---|---|
| base rate | 0.3746 / 0.683 | 0.5106 / 0.965 | 0.5002 / 0.693 | | -13.4% |
| `end_state_hybrid` | 0.3287 / 0.621 | 0.4960 / 0.992 | 0.3462 / 0.512 | **+0.0715** | +4.2% |
| `end_state` | 0.3292 / 0.622 | 0.4977 / 0.992 | 0.3454 / 0.511 | +0.0711 | +4.0% |
| `end_state_per_fold` | 0.3295 / 0.623 | 0.4978 / 0.992 | 0.3456 / 0.511 | +0.0708 | +4.0% |
| `gradient_boosting` | 0.3386 / 0.683 | 0.5019 / 0.981 | 0.3424 / 0.498 | +0.0675 | +3.2% |
| `end_state_dtw` | 0.3424 / 0.652 | 0.5043 / 1.009 | 0.3587 / 0.529 | +0.0600 | +1.3% |
| `ball` | 0.3495 / 0.664 | 0.5083 / 1.020 | 0.3639 / 0.533 | +0.0546 | 0 |
| `multi_agent` | 0.3478 / 0.657 | 0.5126 / 1.033 | 0.3689 / 0.542 | +0.0520 | -0.6% |
| `interaction` | 0.3506 / 0.658 | 0.5130 / 1.025 | 0.3730 / 0.548 | +0.0497 | -1.2% |
| `play2vec` | 0.3640 / 0.690 | 0.5173 / 1.033 | 0.3887 / 0.571 | +0.0385 | -4.0% |

"vs ball" is the relative change in mean Brier score, (ball - method) / ball; in log-loss it is
+4.1% for `end_state_hybrid` and `end_state_per_fold`, +4.2% for `end_state` and +1.2% for
`end_state_dtw`. The methods that were already in the 83-match record (`corpus-83`) gave the same
scores and comparisons: all 75 of their rows in `scores.csv` and 96 in `comparisons.csv` are
byte-identical.

Paired differences in Brier score, method minus baseline (95% bootstrap intervals; below 0 is
better):

| question | comparison | next action | possession end | final third |
|---|---|---|---|---|
| player context | `multi_agent` vs `ball` | -0.0017 (-0.0064, +0.0025) | +0.0043 (+0.0001, +0.0085) | +0.0050 (+0.0002, +0.0099) |
| player interactions | `interaction` vs `multi_agent` | +0.0028 (+0.0003, +0.0053) | +0.0004 (-0.0027, +0.0035) | +0.0040 (+0.0005, +0.0075) |
| **temporal alignment, same features** | **`end_state_dtw` vs `end_state_per_fold`** | **+0.0130 (+0.0090, +0.0171)** | **+0.0065 (+0.0023, +0.0105)** | **+0.0130 (+0.0082, +0.0179)** |
| history added to the end state | `end_state_hybrid` vs `end_state_per_fold` | -0.0008 (-0.0026, +0.0010) | -0.0018 (-0.0039, +0.0002) | +0.0005 (-0.0020, +0.0030) |
| end state added to the history | `end_state_hybrid` vs `end_state_dtw` | -0.0138 (-0.0176, -0.0101) | -0.0083 (-0.0119, -0.0045) | -0.0125 (-0.0169, -0.0079) |
| per-fold scales | `end_state_per_fold` vs `end_state` | +0.0003 (+0.0000, +0.0006) | +0.0001 (-0.0002, +0.0004) | +0.0002 (-0.0001, +0.0006) |

In log-loss, `end_state_dtw` against `end_state_per_fold` is worse on every target too: +0.029
(+0.017, +0.041), +0.017 (+0.002, +0.031) and +0.018 (+0.012, +0.024).

What it says:

- **Temporal alignment does not help when the features are the same; it hurts.** With identical
  features, scaling and forecast rule, comparing the whole path under DTW is worse than comparing
  the end state alone, on every target, in Brier score and in log-loss. So `end_state`'s lead is
  not only its features.
- **The features help too, but less.** Under DTW, the 37 features still beat `ball` on next
  action and final third (-0.0071 and -0.0052, both clear; possession end -0.0040, -0.0084 to
  +0.0004) and in mean gain (+0.060 against +0.055), and they beat `multi_agent` (+0.052). Of
  the 0.0162 in mean Brier gain between `ball` and `end_state_per_fold`, about a third (0.0054,
  `ball` to `end_state_dtw`) goes with the features and two thirds (0.0108, `end_state_dtw` to
  `end_state_per_fold`) with dropping the alignment. This split is one path through two
  differences, not a decomposition that holds whatever the order.
- **The path adds nothing to the end state.** The hybrid is level with `end_state_per_fold` on
  every target. The other way round, adding the end state to the path improves the DTW a lot.
  The training-match validation agreed: every fold gave the end state at least as much weight as
  the path (weight 0.3: 1 fold, 0.4: 2, 0.5: 3, 0.6: 28, 0.7: 16, 0.8: 15, 0.9: 6, 1.0: 12;
  median 0.7). The mean validation Brier score falls from 0.400 at weight 0 to 0.3875 at 0.6 and
  is flat from there (0.388 at 1.0), so the folds' choices among 0.6 to 1.0 are mostly noise. The
  median spreads were 7.53 (end state) and 7.68 (DTW).
- **Player context and interactions, under DTW, do not help.** `multi_agent` is level with `ball`
  on next action and slightly worse on the other two; `interaction` is slightly worse than
  `multi_agent` on next action and final third. Richer per-frame features help only when the end
  state is not drowned by the alignment of the whole path (the `end_state` family).
- **Fitting the scales per fold costs almost nothing.** `end_state_per_fold` is within 0.0003 of
  `end_state` on every target (next action just clear of zero), so the scales fitted on all 83
  matches flattered `end_state` by a negligible amount.
- **Against gradient boosting**, `end_state_per_fold` is better on next action (-0.0091) and level
  on the other two; the hybrid is better on next action (-0.0099) and possession end (-0.0059) and
  level on final third. `end_state_dtw` is level on next action and possession end and worse on
  final third (+0.0163).
- **k:** mean Brier gain at k = 5, 10, 20 and 40 is +0.036, +0.057, +0.071, +0.078 for
  `end_state_per_fold`, +0.024, +0.046, +0.060, +0.065 for `end_state_dtw` and +0.038, +0.057,
  +0.072, +0.077 for the hybrid (`ball`: +0.019, +0.041, +0.055, +0.060). The order holds at
  every k.

**Without SoccerTrack** (D8; 73 matches, 7,415 situations, `without_soccertrack/` in the same
record) the answers are the same. Mean Brier gain: `end_state_per_fold` +0.0730, `end_state`
+0.0729, `end_state_hybrid` +0.0725, `gradient_boosting` +0.0611, `end_state_dtw` +0.0608,
`ball` +0.0531, `multi_agent` +0.0516, `interaction` +0.0488, `play2vec` +0.0371.

| comparison (without SoccerTrack) | next action | possession end | final third |
|---|---|---|---|
| `end_state_dtw` vs `end_state_per_fold` | +0.0150 (+0.0103, +0.0198) | +0.0066 (+0.0021, +0.0111) | +0.0152 (+0.0097, +0.0205) |
| `end_state_hybrid` vs `end_state_per_fold` | +0.0018 (-0.0003, +0.0040) | -0.0017 (-0.0039, +0.0006) | +0.0013 (-0.0013, +0.0038) |
| `end_state_hybrid` vs `end_state_dtw` | -0.0131 (-0.0174, -0.0092) | -0.0082 (-0.0124, -0.0040) | -0.0139 (-0.0188, -0.0086) |
| `multi_agent` vs `ball` | -0.0022 (-0.0074, +0.0029) | +0.0012 (-0.0040, +0.0060) | +0.0056 (-0.0002, +0.0110) |
| `interaction` vs `multi_agent` | +0.0026 (-0.0003, +0.0057) | +0.0007 (-0.0027, +0.0042) | +0.0049 (+0.0010, +0.0086) |

Temporal alignment on the same features is again worse on every target, in log-loss too (+0.040,
+0.018, +0.021, all clear). The hybrid is level with `end_state_per_fold`, its folds chose weights
from 0.4 to 1.0 (median 0.8), and `end_state_per_fold` is level with `end_state` (log-loss within
0.003 either way, none clear). Without SoccerTrack, player context and interactions under DTW are
level with their baselines, except `interaction` on final third (worse). The other methods' rows
are byte-identical to `corpus-83`'s here too (75 and 96 rows).

Ranking time in this run (wall seconds on 14 workers, all 9,088 queries): `end_state_per_fold`
39 s, `end_state_dtw` 245 s, `end_state_hybrid` 4,553 s, of which almost all is the 83 folds'
validation, not retrieval. The latency of a search is in "Speed", below.

## Speed

`stratalign benchmark`, one run per method on 2026-12-11: exact search (every answer verified
against brute force, 3 queries per size, all identical), k = 20, 50 queries of 5 s, 12 threads on
an Apple M4 Max. The 9,088 real situations are augmented with perturbed copies to reach each size
(D15); the copies measure speed only and never enter an accuracy result. Records:
`outputs/benchmarks/2026-12-11_*-12t-ablation`. The hybrid is benchmarked at a fixed weighting, the
evaluation's fold medians (end-state weight 0.7, spreads 7.5 and 7.7; `HYBRID_WEIGHTING` in
`evaluation/benchmark/speed.py`).

Median (p95) query latency in ms, and the index's size at one million:

| method | 10,000 | 100,000 | 1,000,000 | index at 1M |
|---|---|---|---|---|
| `end_state` | 2.0 (2.4) | 3.0 (3.5) | **13.9 (15.7)** | 0.3 GB |
| ball | 2.4 (2.7) | 6.4 (7.3) | 44.9 (52.7) | 2 GB |
| `multi_agent` | 7.5 (8.8) | 24.3 (28.3) | 212.6 (249.7) | 13 GB |
| `end_state_hybrid` | 18.0 (20.1) | 52.4 (58.4) | 470.6 (547.3) | 34 GB |
| `interaction` | 23.9 (32.3) | 75.6 (115.7) | 585.5 (1196.6) | 17 GB |
| `end_state_dtw` | 26.1 (49.7) | 83.0 (225.4) | 621.0 (1706.8) | 34 GB |

- **`end_state_dtw` costs what the interaction DTW costs.** Its index holds 116 states of 37
  features per situation (34 GB at one million, against 0.3 GB for the end state alone), and its
  query time and tail are the slowest measured: 621 ms median, 1.7 s at p95.
- **The hybrid is faster than `end_state_dtw`**, although it computes the same DTW: its end-state
  term is exact and cheap, so its lower bounds are tighter. At one million it scores 166
  candidates exactly against 3,742 for `end_state_dtw`, and its p95 is a third. Its time goes to
  the DTW lower bound over every candidate (450 of its 471 ms).
- **Building** an end-state index takes about 1,150 s at one million for all three end-state
  methods, against 137 s for ball: computing the features of the augmented situations dominates,
  so it is a one-off cost of the corpus, not of the distance.
- **The older records agree:** the p95 at one million of the earlier whole-query benchmarks
  (2026-11-28 and 11-29, 5,831 real situations) was 54.9 ms (ball), 244 (`multi_agent`), 1,145
  (`interaction`) and 15.7 (`end_state`), against 52.7, 250, 1,197 and 15.7 here.

**Accuracy against latency: there is no trade-off.** `end_state` is the fastest method at every
size and level with the most accurate (the hybrid, +0.0711 against +0.0715 mean Brier gain, no
clear difference on any target). The hybrid buys nothing measurable for 34 times its latency and
116 times its index at one million; `end_state_dtw` is both slower and less accurate than
`end_state`. The evaluation's "ranking ms/query" column (`report.md`) is processor time with
per-fold fitting included, not a search latency; the table above is.

## Limits

- It measures prediction, not retrieval quality: two situations can lead to the same outcome
  without being tactically alike.
- The hybrid's weight is noisy: 1,000 validation queries per fold, and neighbouring weights differ
  by little.
