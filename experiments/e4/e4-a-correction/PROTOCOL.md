# E4 correction protocol: a strict single-frame state (configuration A)

**What is corrected.** E4's configuration A, the *current state*, was meant to use only what the
final frame shows. It did not, for two reasons:

1. **It admitted the five current-motion (T2) groups:** `ball_motion`, `team_motion`,
   `player_speed`, `carrier_motion` and `closing_speed`. Each needs the frames of its 0.2 s
   velocity lag.
2. **Its instantaneous (T1) groups were not computed from one frame.** Every feature was computed
   from the whole 5 s situation, and then the last frame was compared. E4's protocol (section 3)
   noted that the goalkeepers are chosen over the window, but wrongly concluded that this cannot
   affect a last-frame configuration. The audit below shows it can.

The correction re-runs A only. B (history-augmented state) and C (full trajectory) and every E4
result file are kept as they are. Every rule below was fixed and committed before any corrected
configuration was scored. Any departure is listed in the README under "Deviations".

## 1. What is reused, and a disclosure

- **Reused unchanged from E4** (`experiments/e4/PROTOCOL.md`):
  - the corpus and the development/test split (37 and 36 matches)
  - the situations and the outcome annotations
  - the distance (weighted RMS, every group at weight 1, physical scales, mirror invariance)
  - retrieval and scoring (k = 20, prior strength 1, leave one match out)
  - the selection objective (macro Brier skill) and its stopping rule (gain ≥ 0.001 with a
    match-level 95% interval above zero, 2,000 resamples, seed 0)
  - the match-level paired bootstrap
- **Reused results:** only E4's frozen selections of B and C (`experiments/e4/results/frozen.json`)
  and, for E4d, E4's cached per-situation test scores of configs that are identical here (the same
  config key and the same situations). B and C are not re-explored or re-selected.
- **Disclosure:** unlike E4, this correction is designed after E4's results were seen, including
  that every E4 branch selected `ball_position`, `around_ball_context` and `team_motion`.
  - No rule here depends on those results. The correction follows from the definition of a
    single-frame state.
  - Forward selection starts again from `ball_position` alone, over every eligible group on
    equal terms, and is fully mechanical.
  - The one E4d row chosen with E4's selection in view is the addition of `team_motion` alone to
    the corrected selection. It is one of the five single-group motion additions, each planned
    alike (section 6, Table C).

## 2. The audit: what a final-frame value may read

A feature is eligible for the corrected A only if its value at the final frame can be computed
from that frame alone, given the situation's fixed metadata: its match, its period, the team in
possession and the period's attacking direction (inferred per period from the whole match's
goalkeeper positions, `pitch_orientation`).

Every feature implementation (`features/*/` and the shared steps in `features/frames.py`) was
read for anything that looks beyond the frame:

| Dependency | Where | Effect on a final-frame value |
|---|---|---|
| **Velocities** (backward differences over 5 frames) | `Frames.lagged_velocity`, `velocity_over` | the five T2 groups: ineligible |
| **1 s and whole-situation summaries** | `ball_start`, `ball_progress`, `ball_peak_speed`, `*_over_1s` | the five T3 groups: ineligible |
| **The goalkeepers**: the player with the most extreme *mean x over the situation* | `outfield()`, used by `attacking_outfield` and `defending_outfield` | changes `team_centroids`, `team_compactness`, `team_extent` and `defensive_line` whenever a player other than the keeper is deepest on average |
| **The players included**: slots observed in every frame | `observed_players()` | none on the population: a situation with a slot observed in only some frames is rejected, so the players of every evaluated situation are those observed in its final frame |
| **The ball carrier**: the attacker nearest the ball, within 2 m | `Frames.carrier`, per frame | none: decided in each frame alone |
| **The nearest defender, nearest attacker, lanes and Voronoi control** | `frames.py`, per frame | none |
| **The check that computes the team-shape features** | `composed.shape_features` | none beyond the keeper above |

**Verdict.** All 19 T1 groups describe one frame, so all 19 stay eligible. But four of them
(`team_centroids`, `team_compactness`, `team_extent`, `defensive_line`) are single-frame only if
the goalkeepers are found in that frame too.

**The correction's rule: every feature of the corrected A is computed from the final frame
alone.** The distance platform does this when a DTW spec sets `feature_frames`
(`Dtw.feature_frames`, written `"feature_frames": 1` in the config): the situation is cut to its
last frame before any feature is computed. Then:

- **the keepers** are the attacker with the smallest x and the defender with the largest x in
  that frame (in attacking coordinates, toward +x);
- **the players** are those observed in that frame;
- **every other step** is per frame already;
- **a velocity or summary** cannot be computed, which makes the T2 and T3 groups undefined
  everywhere, on top of being ineligible.

**How much it matters, measured.** `develop` writes
`results/development/instantaneous_state/feature_audit.csv`: for every feature of the 19 groups,
the number of development situations whose final-frame value differs between the two ways of
computing it (whole situation, final frame alone), and the largest difference. Only the four
keeper-dependent groups are expected to differ, in the situations where an outfield player was
deepest on average or at the final frame.

## 3. The corrected configuration A

| | A (corrected): instantaneous state | B: history-augmented state (E4) | C: full trajectory (E4) |
|---|---|---|---|
| Name in code | `instantaneous_state` | `history_state` | `trajectory` |
| Features computed from | the final frame alone | the whole 5 s | the whole 5 s |
| Compared frames | the final frame | the final frame | all 125 |
| DTW | none | none | band of 10 frames (0.4 s) |
| Eligible groups | T1 only (19) | T1 + T2 + T3 (29) | T1 + T2 + T3 (29) |
| Config key | `final_frame_<digest>` | `last_frame_<digest>` | `trajectory_<digest>` |

- **Configs:** `time` is `{"kind": "dtw", "band_frames": 0, "last_frames": 1, "feature_frames": 1}`.
  A config without `feature_frames` (every E4 config) computes from the whole situation as before.
- **Feature table:** the 19 groups' features (48 columns) are computed once per situation from its
  final frame (`evaluation.FINAL_FRAME_GROUPS`), and every corrected config reads its columns.
- **Population:** E4's. Computing from one frame cannot fail where the whole window passed, and the
  results record a check that every config was scored on the same situations.

## 4. E4a and E4b (development matches)

- **E4a:** for each category, a standalone, an additive (ball + the category) and a removal (the
  19 groups minus the category) trial.
  - **Eligible** (with their eligible groups): `ball_positioning` (3), `team_shape` (3),
    `tactical_positioning` (5), `local_interactions` (6 of its 8: not `carrier_motion` or
    `closing_speed`) and `space_and_opportunities` (2).
  - **Ineligible**, recorded as such and never as a zero contribution: `ball_dynamics`,
    `team_dynamics` and `historical_context`, which have no T1 group.
- **E4b:** the same three trials for each of the 19 groups.
- **References:** ball-only, the original multi-agent composition and the full 19-group
  representation, all computed from the final frame alone.
- **Unsupported configs** are N/A as in E4: the carrier flag alone, and any composition with an
  undefined frame (for example the carrier-dependent groups alone when no one has the ball).
- **Figures:** the E4a bars and the E4b heatmaps (standalone, additive, removal; Brier and
  log-loss; by target) with the corrected A in place of E4's A, beside E4's own B and C results.

## 5. E4c: forward selection (development matches)

From `ball_position` alone, over the 19 eligible groups, with E4's rule unchanged (section 1). The
selection is not initialised from E4's or from anything else. It is frozen, with every E4d row
below, in `results/frozen.json`, which is committed before any test match is scored.

## 6. E4d (test matches, after freezing)

Leave one match out within the 36 test matches, as in E4.

- **Table A, end to end:**
  - the global base rate (its own row, skill 0)
  - the original ball-only method (`ball`, native)
  - play2vec
  - the normalised ball-only representation (`ball_position` at its physical scales) in the
    corrected A
  - the original multi-agent composition in its E1 setting (the trajectory)
  - the full 19-group corrected A
  - the corrected selection
  - E4's selected B and selected C, unchanged
- **Table B, one composition under every temporal representation it allows:** ball-only, the
  original multi-agent composition, the full 19 groups, the corrected selection, and E4's B and C
  selections. Each is compared:
  - from the final frame alone (`@final_frame`), when every group is T1
  - at the final frame with features from the whole situation (`@last_frame`, as B compares)
  - along the trajectory with DTW (`@trajectory`, as C compares)

  The corrected selection along the trajectory, and the full 19 groups along the trajectory, are
  targeted matched-composition controls. They are not a new exploration of C.
- **Table C, what motion and history add to the corrected state:** the corrected selection at the
  last frame, plus:
  - each of the five T2 groups alone
  - all five T2 groups
  - all five T3 groups
  - all ten

  Each is compared with the corrected selection at the last frame with the same feature
  computation (`selected_instantaneous_state@last_frame`), so that only the added groups differ.
- **Planned comparisons** (`evaluation.correction_comparisons`), each with match-level 95% paired
  bootstrap intervals for Brier gain and log-loss gain on each target, and for the macro Brier
  skill:
  - the corrected selection against every other Table A row
  - within each Table B composition, every pair of its representations
  - each Table C addition against the corrected selection at the last frame
- **Reuse:** a Table A or B row whose config E4 already scored on the test matches (E4's selected B
  and C, the original multi-agent composition, ball-only along the trajectory) is read from E4's
  cached per-situation scores, after a check that the situations are identical.

Nothing selected is changed after the test results are seen.

## 7. Reporting

- **Per target, separately:** Brier score, Brier skill, log-loss and log-loss gain, for next
  action, possession end and final-third entry.
- **The macro Brier skill** stays the selection objective. Conclusions are drawn from the per-target
  results as well, not from the macro score alone.
- **What changed from E4:** the corrected A beside E4's A, on development and on test, with what
  the audit measured.

## 8. Tests

- **The configuration:** only the 19 T1 groups are eligible; none of the five T2 groups can be
  compared; it compares the final frame, computed from that frame alone.
- **Single-frame values:** for every T1 group, at a final frame with a ball carrier and at one
  without, the corrected value is unchanged when the frames before it are removed (all, or half),
  or rewritten (other paths, another ball, and a defender and an attacker deeper than their
  keepers in every earlier frame), given the same final frame and metadata.
- **The flaw it removes:** computed over the whole situation, the same rewriting changes the four
  keeper-dependent groups at the final frame.
- **The platform:** `feature_frames` cuts the situation before any feature is computed, its
  configs round-trip through JSON, and a config without it reads and writes as before.
- **Configs and plan:** `final_frame_` keys, the ineligible categories, removal from the 19
  groups, every planned E4d row and comparison, and identical keys where a row reuses E4's.
- **Scoring:** the final-frame table ranks exactly as the standard distance does; the audit
  counts; the base rate has zero skill over itself.

## 9. Planned workload

- **Development:** 71 distinct configs for E4a, E4b and the references, plus at most 18 per
  selection iteration, all compared at one frame (in E4, each took 15 to 25 s to rank).
- **Test:** about 20 new single-frame and last-frame configs, two new trajectory configs, the two
  built-in methods, and the reused E4 scores.
