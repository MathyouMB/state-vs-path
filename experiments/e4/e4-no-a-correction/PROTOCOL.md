# E4 protocol: tactical feature exploration and ablation

**RQ4: Which tactical feature groups contribute to predictive validity, and how does their
contribution depend on the temporal representation?**

Every rule below was fixed and committed before any E4 configuration was scored. The commit
that adds this file comes before the first result file in `git log`. Any departure from it
is listed in the README under "Deviations", with the reason.

## 1. Independence

- **What E4 reuses:** E4 reuses software only. That means the feature implementations, the
  distance platform (`DistanceSpec`, JSON configs, the weighted RMS frame cost, mirror
  invariance), the leave-one-match-out evaluation, the scoring rules and the D39/D57 split.
- **What E4 does not reuse:** no earlier feature-selection result, ranking, optimised
  composition, weight or temporal tuning informs it. The earlier DTW feature ablation
  (`docs/methods/dtw_ablation*`, PR #261) was not opened while E4 was designed or run.
- **The only finding behind E4's settings:** none. E1's DTW band (10 frames) is a predefined
  setting, not a result. The three temporal configurations are those of the specification.
- **A disclosure:** the agent's notes from earlier sessions hold a one-line summary of an earlier
  DTW ablation's winning groups. No rule here refers to it. Every group enters each branch's
  selection on equal terms, starting from `ball_position` alone, and the selection is fully
  mechanical (section 8).

## 2. Feature taxonomy

The 29 groups of `distance_similarity_functions.features` fall into 8 categories.
`evaluation.feature_taxonomy.CATEGORIES` lists them, and a test checks that every group sits
in exactly one category.

| Category | Groups |
|---|---|
| Ball positioning | `ball_position`, `pitch_context`, `byline` |
| Ball dynamics | `ball_motion` |
| Historical context | `ball_start`, `ball_progress`, `ball_peak_speed`, `ball_motion_over_1s`, `team_motion_over_1s` |
| Team shape | `team_centroids`, `team_compactness`, `team_extent` |
| Team dynamics | `team_motion`, `player_speed` |
| Tactical positioning | `attacking_line`, `defensive_line`, `offside_line`, `relative_lines`, `box_presence` |
| Local player interactions | `around_ball_context`, `carrier_motion`, `carrier_status`, `closing_speed`, `defensive_pressure`, `nearest_defender_position`, `nearest_defenders`, `offensive_support` |
| Space and opportunities | `passing_lanes`, `space_control` |

## 3. Temporal classes, checked against the code

`evaluation.feature_taxonomy.TEMPORAL_CLASSES` holds each group's temporal class. Tests check
every class against the implementations on synthetic tracking (section 11).

- **T1, instantaneous (19 groups):** one frame determines the value.
- **T2, current motion (5):** `ball_motion`, `team_motion`, `player_speed`, `carrier_motion`
  and `closing_speed`. Each value comes from the frame and the one 5 frames (0.2 s) before it,
  by a backward difference (`Frames.velocity_over`).
- **T3, historical summary (5):** `ball_start`, `ball_progress`, `ball_peak_speed`,
  `ball_motion_over_1s` and `team_motion_over_1s`. Each depends on the situation's first frame,
  its running maximum or the last second.

Two classifications needed a closer look. Neither changes the specification's classes:

- **`carrier_motion`** is the velocity of the *attacker nearest the ball*, so it is defined
  whether or not a carrier is assigned. It is T2 because it needs the 5 frames before.
- **`ball_peak_speed_1s`** spans the last second, and `ball_peak_speed_so_far` the whole
  situation. Both are T3.

**Causality.** Every feature at frame t reads only frames up to t: velocities are backward
differences, and the summaries use the first frame, running maxima or trailing windows. Each
situation is cut to the first 5 s of its possession before any feature is computed, and
possessions that end inside those 5 s are excluded (`situation_corpus`). So nothing after the
query's endpoint is ever seen, and the outcomes come strictly after it. A test checks that
changing frames after t leaves every feature at t unchanged.

**One window-level choice (a discrepancy with "one frame", recorded before running).** Two
choices are made once per situation, over its whole 5 s window, rather than frame by frame:

- **The goalkeepers:** the player with the most extreme mean x over the window.
- **The players included:** the slots observed in every frame of the window.

The T1 groups that use outfield players or keepers are classed as instantaneous, but in the
trajectory configuration their value at an early frame can depend on these choices, which see
later frames of the same window. This changes neither the last-frame configurations (A and B),
whose compared frame is the endpoint, nor causality with respect to the query: nothing after the
endpoint is read. It is kept as the platform defines it, not changed for E4.

## 4. Temporal configurations

| | A: current state | B: history-augmented state | C: full trajectory |
|---|---|---|---|
| Name in code | `current_state` | `history_state` | `trajectory` |
| Observation window | 5 s (125 frames) | 5 s | 5 s |
| Comparison frames | last frame | last frame | all 125 |
| DTW | none (`band_frames` 0) | none | band of 10 frames (0.4 s), E1's |
| Eligible groups | T1 + T2 (24) | T1 + T2 + T3 (29) | T1 + T2 + T3 (29) |

- **Features use the whole window.** Every feature is computed from all 125 frames, and the
  compared frames are picked afterwards (`Dtw.last_frames`).
- **A and B compare the same way.** The same groups therefore give the same config under both,
  and that config is evaluated once.
- **Wording.** A last-frame configuration that includes T3 groups is called a
  *history-augmented state*.

## 5. Data

- **Corpus:** a fresh corpus prepared from Metrica, IDSSE and PFF
  (`stratalign prepare --datasets metrica idsse pff`), 73 matches.
- **Split:**
  - **Development:** D39/D57's 37 matches, holding 3,703 situations (PFF 32 matches and 3,114
    situations, IDSSE 4 and 453, Metrica 1 and 136). E4a to E4c use only these, with leave one
    match out among them.
  - **Test:** 36 matches, kept for E4d.
  - **Rules:** the same situations and exclusion rules apply to every config (`load_corpus`).
- **The same population everywhere.** Every config is scored on the same queries for each
  target, and the results record a check of this.
- **Fitted quantities:** only the held-out base rate, which comes from the other matches of the
  same split. The feature scales are fixed physical constants, so nothing is fitted to the data.

## 6. Distance

The same formulation applies to every E4 config. `evaluation.ablation_configs.AblationConfig`
writes each config as a `stratalign spec`-style JSON file.

- **Frame cost:** `weighted_rms`. Within a group it is the RMS of the scaled feature
  differences. Across groups it is the weighted mean, with every group at weight 1. A group with
  more features therefore does not count more.
- **Scales:** each feature's own physical scale (`Feature.scale`). Nothing is fitted and nothing
  is tuned per config.
- **Mirror invariance** is on. The carrier distance (2 m) and the velocity lag (5 frames) are the
  platform's constants.
- **`carrier_status`** is compared as the carrier flag, as every config compares it (D53). With
  weight 1 this is the same arithmetic as a 0/1 group.
- **Missing values:** the platform's rule.
  - A group with any undefined feature in a frame is left out of that frame's cost, and the
    other groups' weights are renormalised.
  - If no group is defined in a compared frame, that frame's cost is undefined, and so is the
    situation's distance to every other situation.
  - Such a config is **unsupported**. It is recorded as N/A with the number of situations
    affected, checked on the feature table before ranking (`undefined_situations`).
  - No situation is dropped and no value is substituted.
- **The carrier flag alone** is not a distance the platform accepts, since a config of only the
  flag has no group to compare. Its standalone trial is N/A.

## 7. Evaluation

- **Settings:** k = 20, prior strength 1, at most 60 ranked neighbours, other-match candidates
  only, the same query endpoints and the same outcome definitions (next action, possession end,
  final-third entry).
- **Retrieval:** brute force for the last-frame configs, and the cascade for the trajectory
  configs. Both give identical rankings (`RETRIEVERS`).
- **Per target**, with the base rate scored on the same situations, E4 reports:
  - the Brier score and log-loss
  - Brier gain = base Brier − method Brier
  - log-loss gain = base log-loss − method log-loss
- **Selection objective (primary):** `SelectionScore` is the mean over the three targets of
  BrierSkill(t), where BrierSkill(t) = 1 − method Brier(t) / base-rate Brier(t). The code checks
  that every denominator is positive. Log-loss is reported, never optimised. The mean raw Brier
  gain is reported too.
- **Contributions:**
  - additive = Gain(ball + X) − Gain(ball)
  - removal = Gain(full) − Gain(full − X)

  Both are positive when X helps. Each is given for Brier, log-loss and the selection score,
  with a match-level 95% paired-bootstrap interval (2,000 resamples, seed 0).
- **Match-level intervals** (`paired_match_bootstrap`, `selection_score_difference`) resample
  whole matches, so situations from one match stay together.

## 8. Forward selection (E4c)

The procedure is the same in each of the three branches, run independently:

1. **Start** from `ball_position` alone.
2. **Evaluate every candidate.** Each iteration adds each remaining eligible group to the current
   selection in turn and evaluates the result. All remaining groups are candidates every time.
3. **Pick the best candidate.** That is the highest `SelectionScore`. An exact tie goes to the
   group whose name sorts first.
4. **Keep it only if its gain qualifies.** The gain in `SelectionScore` over the current selection
   must be:
   - at least **0.001**, and
   - with a **match-level 95% bootstrap interval whose lower end is above zero** (2,000
     resamples, seed 0).

   If the best candidate does not qualify, selection stops. Its runners-up are not tested.
5. **Stop** when no candidate qualifies, or when every eligible group has been selected.

**Why this threshold.** A gain of 0.001 is a tenth of a skill point averaged over the three
targets, too small to justify another feature group. There are only 37 development matches, and
a greedy search over 24 to 29 candidates picks the luckiest one. The interval requirement keeps
noise from being selected. Both parts were set before any E4 result.

## 9. E4a and E4b

- **E4a:** for each eligible category, in each temporal configuration, a standalone trial (the
  category's eligible groups), an additive one (ball + the category, with `ball_position` not
  repeated) and a removal one (the full eligible representation minus the category).
  - Historical context is ineligible for the current state.
- **E4b:** the same three trials for every eligible group: 24 in the current state and 29 in the
  other two.
  - The additive trial of `ball_position` is ball-only itself, so its contribution is zero by
    definition.
  - E4a is not used to filter E4b.
- **References** within each temporal configuration: ball-only (`ball_position`), the original
  multi-agent composition (E1's `ball_position`, `team_centroids`, `team_compactness`,
  `team_extent`) and the full eligible representation.
- **Shared configs.** Identical configs are evaluated once and shared: the same groups compared
  the same way, including across the current and history-augmented states.

## 10. E4d (test matches, after freezing)

`frozen.json` is written and committed after E4c and before any test match is scored. It holds
the three selected compositions and every configuration below. E4d uses leave one match out
within the 36 test matches.

- **Benchmark A, end to end:**
  - the base rate
  - the original ball-only method (`ball`, native: DTW over all frames, Euclidean in metres)
  - play2vec (refitted for each held-out match on the other test matches)
  - the original multi-agent composition. In its native E1 setting this is the trajectory
    config of its four groups.
  - the full eligible representation in A, B and C
  - the three selected representations
- **Benchmark B, the same composition by last frame and by trajectory:** ball-only, the original
  multi-agent composition and each selected composition. Each is compared at the last frame and
  over the trajectory with DTW, with every other setting the same. Where historical summaries
  are present, the last-frame row is a history-augmented state.
- **Benchmark C, what the historical summaries add:**
  - the current-state selection
  - the current-state selection plus all five T3 groups
  - the history-augmented selection
  - the history-augmented selection without its T3 groups

  Identical configs are marked as such.
- **Primary comparisons**, each with match-level 95% intervals on every target and metric and on
  the selection score:
  - each selected representation against ball-only and against the full eligible
    representation of its own temporal configuration, and against the original multi-agent
    composition
  - in Benchmark B, last frame against trajectory for each row
  - in Benchmark C, the two pairs above

Nothing selected is changed after the test results have been seen.

## 11. Tests

The tests cover:

- **The taxonomy:** completeness and uniqueness.
- **Temporal eligibility:** 24, 29 and 29 eligible groups.
- **Temporal classes:** a T1 group computed from the single frame equals its value in the full
  window, and a T2 group needs only the lag frames.
- **Causality:** changing frames after t leaves the features at t unchanged.
- **Configs:**
  - how they are generated and de-duplicated
  - that A and B share last-frame configs
  - that no T3 group is used in A
- **Missing values:** the unsupported check, and the carrier flag alone.
- **Determinism:** of forward selection, including tie-breaking and the stopping rule.
- **The match-level bootstrap.**
- **Consistency:** table-based distances rank exactly as the standard ones.

## 12. Planned workload

- **Configurations:** 24 + 3 E4a trials and 87 E4b trials per temporal configuration, before
  de-duplication. Forward selection adds at most about 28 configs per iteration.
- **Cost on the development matches:**
  - Computing the feature table takes about 20 s.
  - A last-frame config ranks in a few seconds.
  - A trajectory config ranks in about 20 s with 4 groups and about 5 min with all 29.
  - So A and B take about an hour together, and C about 5 to 6 hours.
- **E4d** takes about half an hour on the test matches.
- **Resumption:** results are cached per config, so an interrupted run resumes without repeating
  completed work.
