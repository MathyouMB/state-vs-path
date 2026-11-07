# P4-a data feasibility: interaction-aware historical experience retrieval

Assessed 2026-10-18. Scope: the five local providers under `data/raw/` (Metrica, SkillCorner, IDSSE,
SoccerTrack-v2 v1.2, PFF World Cup 2022). **Nothing was implemented for the experiment itself**; no
retrieval, similarity, or prediction code exists. `data/raw` was only read.

Nearly every number below comes from full-corpus passes over all 73 local matches (not the single-match
samples used by the earlier inspectors); the few one-off checks on a subset say so where they appear. The code is in [`scripts/feasibility/`](../scripts/feasibility/) and the
raw per-match outputs are in [`docs/feasibility_results/`](feasibility_results/). Reproduce with the
steps at the end.

## 1. Verdict

**Feasible, with one hard constraint and several traps.** The hard constraint: no provider supplies
everything the three-way comparison needs. Complete, independently observed 22-player tracking (IDSSE) has
the weakest event timing; precisely synchronized events (PFF) come with broadcast-estimated positions for
about half of the players in play; "carry/dribble" as a labelled next action exists only in the two least suitable sources.

| Question | Answer |
|---|---|
| Full multi-agent tracking (ball + both teams, 25–30 Hz) | **Yes** in IDSSE, Metrica, SoccerTrack-v2 (quantized), PFF (but 47% of in-play player-frames are model-estimated). SkillCorner is 10 Hz and 36% of in-play player-frames are extrapolated. |
| Interaction features (pairwise distance, relative position/velocity, group shape) | **Yes, all derivable** from positions. None are provider-supplied. Velocity must be finite-differenced (and smoothed for SoccerTrack-v2). |
| Ball carrier | **Direct** in SkillCorner (per-frame `possession.player_id`) and as event actor in PFF/IDSSE/Metrica/SoccerTrack-v2; **otherwise inferred** by nearest-player-to-ball (88–97% top-1 vs event actors where timing is good; 74% on PFF raw positions, 49% on IDSSE because of event timing). |
| 5 s observation windows paired with a future interval | **Yes.** 8k–79k coverage-qualified anchors per provider, but only ~930–9,500 are non-overlapping (10 s apart). Never treat sliding windows as independent. |
| Next-action label | **Pass / shot / other: yes.** **Carry/dribble: no usable source** except SoccerTrack-v2 `DRIVE` (10 amateur matches, event-anchored ball) and Metrica Game 3. Do not invent it elsewhere. |
| Possession-chain outcome label | **Yes**: turnover, shot generation, territorial advancement are derivable everywhere. SkillCorner and PFF annotate parts directly. |
| Unified multi-provider corpus | **Not for the first experiment.** Rates, visibility semantics, event timing quality, and ball provenance differ too much. |

**Recommendation.** Run the first controlled comparison on **one provider, SkillCorner** (20 matches),
restricting both Approach 2 and Approach 3 to the same near-ball neighbourhood. Replicate separately on
**PFF** (33 matches, best event sync) and use **IDSSE** only as a complete-observation sensitivity check
for possession-chain labels. Do not pool providers until a single-provider result exists. The reasoning
and the gating checks are in §7.

## 2. How things were measured

- **Common view.** Every provider was parsed to one in-memory form (metric pitch-centre coordinates,
  per-frame quality code, event table). Provider fields are never combined; adapters are in
  `scripts/feasibility/loaders.py`.
- **In play.** IDSSE `BallStatus==1`; SoccerTrack-v2 `ballStatus != BALLOUT` (8 of 10 matches);
  SkillCorner non-empty `possession.group`; Metrica ball present; PFF derived from `OUT` events (approximate).
- **Usable window.** Anchor on a 1 s grid. Observation = previous 5 s, future = next 5 s, inside one
  period. Observation window needs ball present and ≥20 players with valid x/y in ≥95% of frames, in play
  in ≥95%; future needs ball present ≥90% and in play ≥80%. *Strict* adds ≥18 players **observed**
  (PFF `VISIBLE`, SkillCorner `is_detected`) in ≥95% of frames.
- **Disjoint windows.** Greedy selection with anchors ≥10 s apart (obs + future do not overlap). This is
  the honest upper bound on independent grid examples.
- **Thresholds are my choices**, not provider guidance; tell me if the project fixes others.

## 3. Tracking availability (request item 1)

| | Metrica | SkillCorner | IDSSE | SoccerTrack-v2 | PFF WC22 |
|---|---|---|---|---|---|
| Matches / hours tracked | 3 / 4.8 | 20 / 32.8 | 7 / 11.1 | 10 / 15.5 | 33 / 57.1 |
| Measured rate (Hz) | 25.0 | 10.0 | 25.0 | 25.0 | 29.97 |
| Timestamp regularity | exact 0.04 s | exact 0.1 s | exact 0.04 s | exact (frame index) | duplicated frames: mean 289 per period (range 21–631, longest run 23 frames ≈ 0.8 s); rest regular |
| Ball x/y present, all frames | 62.6% | 74.3% | 100% | 100% | 56.1% |
| Ball x/y present, in play | NaN = dead ball, so 100% by construction | 98.0% | 100% | 100% | 90.8% |
| Ball independently observed, in play | n/a (no flag; ~12.6% of Game 1 frames sit exactly on a player) | 92.3% (`is_detected`) | present 100%, no estimated flag; 0.8% of frames sit on a player | **0%** (event-anchored reconstruction, §4.1) | 62.6% (`VISIBLE`); remainder `ESTIMATED` |
| Both teams | yes | yes | yes | yes | yes |
| Player ID stable across frames | column identity | `player_id` | `PersonId` | `player_id` | team + jersey → roster; **0 duplicate (team, shirt) keys in all 33 rosters** |
| Players with valid x/y per frame (in play) | 22.0 | 21.6 (players are listed in only 74% of all frames) | 21.8 (≥20 in 100% of frames) | 22.0 | 22.0 |
| Players **observed** per in-play frame | 22.0 | **13.8** (64% of listed); ≥18 observed in 21.8% of frames, ≥11 in 83% | 21.8 | 22.0 | **11.7** `VISIBLE` (53%); ≥18 in 16.8% of frames, ≥11 in 67% |
| Observed share of players within 15 m of ball | n/a (all) | **92.5%** | n/a (all) | n/a (all) | **82.5%** |
| Frames where position changes between consecutive frames | 99% | 99.7% | 95% | **11.7%** | 99.7% |
| 1 s-displacement speed 99.9th pct (m/s) | 7.7 | 7.9 | 7.9 | 8.0 | 8.2 |
| 1 s speeds > 12 m/s (teleport/ID-swap flag) | 0% | <0.01% | 0% | 0% | <0.01% |

What this means:

- **Plausibility, not proof, of stable IDs.** Essentially no 1 s speed exceeds 12 m/s in any provider, so
  there is no evidence of gross identity jumps. Swaps between adjacent players cannot be detected this way.
- **Missing players are not the problem; unobserved players are.** PFF and SkillCorner always list ~22
  players, but a third to a half of the in-play player-frames are model-estimated/extrapolated (away from
  the broadcast camera). Near the ball the
  observed share is high (82.5% PFF, 92.5% SkillCorner). Far-field features (team centroid, compactness,
  line height) lean on estimates in those two providers.
- **SoccerTrack-v2 positions are quantized.** All coordinates are multiples of 1.05 m × 0.68 m (a 1% grid
  of the pitch) and change in only ~12% of frames (median 5 frames between changes), consistent with the
  raw `tracker_box` source that stores `loc="[0.5, 0.64]"` at two decimals. Frame-level velocity is
  meaningless (99th pct. of 25 Hz finite-difference speed is 17 m/s). 1 s displacement is plausible.
- **Velocity.** Computable everywhere from consecutive positions with timestamps. Provider speed exists
  only in IDSSE (all objects) and PFF raw players; it is not needed.
- **Coordinates.** All providers except Metrica are already metres with a pitch-centre origin. Metrica is
  `[0,1]` and rescales with the declared 105×68 (SkillCorner stores pitch size per match, e.g. 104×68).
  Attack direction can be inferred uniformly with a **deepest-player rule** (the player with the most
  extreme mean x per team is the goalkeeper; the team defends that end). Validated against declared
  direction: SkillCorner 40/40 periods, Metrica Game 3 2/2, PFF 66/66 regular-time periods, and the two PFF
  matches that went to extra time (the rule is right; a naive "same as 1st/2nd half" assumption is wrong
  there, see §4.3). It gave opposite-signed teams in 149 of 150 match-periods overall; the exception is IDSSE
  `J03WR9` period 2, where the declared kickoff `TeamLeft/TeamRight` must be used instead. SoccerTrack-v2 and
  Metrica Games 1–2 have no declared direction to validate against, so the rule is unconfirmed there.

## 4. Findings that correct or extend the earlier reports

These were discovered by running the full corpus and are not in `dataset_comparison.md` or
`canonical_tracking_representation.md`.

### 4.1 SoccerTrack-v2

1. **The `raw/` directory is not just provenance.** `*_tracker_box_data.xml` holds the source tracker
   per frame: 22 player `loc` values, a `<ball>` element, and a per-frame `ballStatus`
   (`HOME`/`AWAY`/`BALLOUT`/`NEUTRAL`). The auxiliary ball NPZ **is** that tracker ball: after a per-half
   integer clock offset (0–30 frames, i.e. up to 1.2 s; found by search) the two agree within 0.6 m in
   ≥99.99% of frames in all 20 halves. So the raw tracker clock is not the GSR frame clock, and the raw
   files must be re-aligned before any join. The NPZ `status` codes are decoded by count match against
   `ballStatus`: **0 = ball out, 1 = home, 2 = away, 3 = neutral, 4 = in play (no possession
   information)**. Home/away/neutral counts agree to within a frame; ball-out differs by ≤1.3% because the
   clip is trimmed. Matches `132831` and `132877` only have code 4, so they have no out-of-play or
   possession flag at all.
2. **The ball is piecewise linear between annotated events.** In every one of the 10 matches, 83–94% of
   inter-event segments lie within 0.7 m of a straight line between the ball positions at the two event
   times (37–50% for random times). So the ball position inside a window that ends between events is an
   interpolation **toward the next event's location, which is future information.** Any ball-based
   retrieval on this provider must truncate the ball channel at the last event ≤ the query time.
3. **Raw event coordinates are in a transposed, team-relative frame.** In `player_nodes.csv`, event `x`
   correlates ±0.94–1.00 with the actor's tracked **y** and event `y` with tracked **x**, with the sign
   flipping by team, in all 10 matches. They are not usable as tracking-frame positions without a per-team
   transform. The 12-class BAS file has no positions at all, so labels do not need them.
4. **Match `132831` is not synchronized.** Actor-to-ball distance at event times has median 3.56 m even at
   the best offset (13% within 1.5 m, vs 52–78% in the other nine). Exclude it until checked.
5. Event timing in the other nine is tight (best offset 0.0 s in all; 62% within 1.5 m, 89% within 3 m, limited
   by the 1 m quantization). Team metadata in all ten matches are Japanese university and club sides
   (e.g. University of Tsukuba teams, Sakushin Gakuin University, Matsudo City FC), so the domain is
   amateur and not comparable to the other providers.

### 4.2 IDSSE

1. **Event timestamps are the weakest link.** Only **30%** of on-ball events have the actor within 1.5 m of
   the ball at the stated time (40% within 3 m). Each match has a different constant offset, from −1.8 s to
   +1.2 s, and even at its best offset only 38–45% are within 1.5 m, so the error is per-event jitter, not
   just a clock offset. Only the ~19–26 shots per match carry tracking-calibrated frames
   (`CalculatedFrame`; 19, 25 and 26 in the three matches checked).
2. **Event/tracking spatial frames are the same orientation.** Event `X/Y-Position` equals the tracking
   frame translated by (+52.5, +34) with **no flip** (median 0.85–1.08 m against the ball at the 19
   calibrated shot frames; flipped variants are 13–80 m off). The earlier note that the y convention
   differs is not supported.
3. `BallPossession` codes: 1 = home, 2 = away (nearest-player team agreement 87.6% within 2 m; the swapped
   mapping would give ~12%). `BallStatus==1` marks the ball alive (55% of frames, a plausible in-play share).
4. Local files are `J03WMX, J03WN1, J03WOH, J03WOY, J03WPY, J03WQQ, J03WR9`, not the seven IDs listed in
   the dataset README (`J03WPF`, `J03WQF` absent). Doesn't matter for use, but not the mirror's list.

### 4.3 PFF World Cup 2022

1. **The smoothed ball is snapped to the carrier.** In ~44–50% of frames the smoothed ball lies within 5 cm of
   a smoothed player position (checked on six matches); the raw ball almost never does (0.0–0.1%). The
   previously proposed default (smoothed positions as primary) therefore makes carrier estimation circular
   (97% nearest-player accuracy vs event actors on smoothed data; **74% on raw**, the honest figure) and
   makes a ball-only baseline partly a carrier-trajectory baseline. Smoothing is also non-causal. Choose
   raw vs smoothed deliberately and run both as a sensitivity analysis.
2. **Duplicated frames**: 21–631 repeated timestamps per period (mean 289, longest run 23 frames).
   Index-based time drifts from the true clock by up to ~21 s by the end of the worst period, so use
   timestamps (my first sync check failed for exactly this reason).
3. Two matches (`10503`, `10508`) have events only in the 2025-03-14 snapshot: no `sequence`
   (possession-sequence ID) and no embedded positions. `10508` and `10517` have extra time; their periods 3/4
   attack in the opposite direction to what a "same as periods 1/2" rule gives.
4. **Event/tracking sync is exact where it can be tested.** In match 3813 (the only one I compared), the
   player positions embedded in events equal the raw tracking frame at the event time (error ~1e-6 m at offset
   0 or ±1 frame). Across all 33 matches, 93% of on-ball events have the actor within 1.5 m of the (snapped,
   smoothed) ball.
5. Events use jersey→roster joins; every join succeeded and was unique.

### 4.4 SkillCorner

1. Event frames lead the tracked ball contact by a constant **0.2 s** in all 20 matches (best offset
   +0.2 s everywhere), and 93% of possessions have the actor within 3 m at the stated time. Add 0.2 s
   (or anchor by frame and test).
2. Per-frame carrier (`possession.player_id`) agrees with the nearest player 97% when the ball is within 3 m
   of someone. `possession.group` is also the only usable in-play flag.
3. `dynamic_events.csv` also contains `passing_option`, `off_ball_run`, pressure, and `lead_to_shot` style
   columns. These are **provider-computed interaction annotations** and future-informed outcomes. They must
   not be used as retrieval features, or Approach 3 gets information Approach 2 does not.

### 4.5 Metrica

- Ball NaN is dead-ball time: the ball is missing at 0% of `PASS`/`BALL OUT`/`RECOVERY` timestamps and at
  0–16% of `SET PIECE` timestamps; present 62.6% overall.
- Game 3's 22 tracking slots must be read from the EPTS `PlayerChannel` definitions (the XML lists 35 squad
  players; the file has 22 channels). Reading the first 22 listed players would silently mis-assign
  identities.
- ~12.6% of frames (Game 1) have the ball exactly at a player's position (<5 cm), so part of its ball
  track is carrier-derived. SkillCorner is 0.1%, IDSSE 0.8%.
- Only Game 3 (and not Games 1–2) has `CARRY` events and a declared attack direction.

## 5. Interaction representation (request item 2)

| Feature | Status | Evidence / limitation |
|---|---|---|
| Pairwise distances, teammate/opponent relative positions | **Direct** | Needs only x/y at one timestamp. Reliable for observed players; estimated for the rest (PFF, SkillCorner). |
| Relative velocity | **Derived** | Finite differences over ≥0.5 s. Not provider-supplied. SoccerTrack-v2 needs ≥1 s smoothing (quantization). |
| Distance change over time | **Derived** | Same data; inherits the visibility caveat. |
| Team centroid, width, depth, compactness | **Derived** | Biased where players are estimated (36% of in-play SkillCorner and 47% of in-play PFF player-frames). |
| Distance to ball carrier | **Needs a carrier** | See below. |
| Ball carrier | **Direct in SkillCorner; otherwise inferred** | See below. |

**Carrier accuracy** (nearest player to the ball equals the event's actor, at the stated event time):

| Provider | Top-1 | Notes |
|---|---|---|
| Metrica | 97% | partly circular (ball partly carrier-derived) |
| PFF | 97% smoothed / **74% raw** | smoothed is circular; use raw for the honest figure |
| SkillCorner | 91% (96% within 1 m tie) | provider also gives per-frame carrier; 97% agreement |
| SoccerTrack-v2 | 88% | ball event-anchored, so partly circular; 1 m quantization |
| IDSSE | **49%** | caused by event timing jitter (§4.2), not by tracking |

Frame-level possession-team flags exist in SkillCorner, IDSSE and 8 SoccerTrack-v2 matches. Their agreement
with nearest-player team (ball within 2 m) is 82%, 88%, and 85% (83–87% per match) respectively, so treat
them as annotation, not ground truth. Using the provider's carrier as a query feature at anchor time can leak: event/possession
boundaries may be computed with future frames. Prefer a causal estimator (nearest player, past frames only)
and validate it against the provider flag.

## 6. Historical windows and labels (request items 3 and 4)

### 6.1 Windows

Totals over all matches; "per match" is mean (min–max). 1 s grid anchors, 5 s + 5 s windows.

| | Metrica | SkillCorner | IDSSE | SoccerTrack-v2 | PFF |
|---|---|---|---|---|---|
| Anchors (grid) | 17,139 | 117,855 | 39,973 | 55,721 | 204,577 |
| Coverage-qualified (obs + future) | 8,103 | 46,855 | 16,535 | 36,670 (25,801 in 8 matches with ball-out flag) | 78,813 |
| ... with ≥18 players **observed** | 8,103 | 4,256 | 16,535 | 36,670 | **6,032** |
| ... with near-ball players observed* | n/a | 36,859 | n/a | n/a | 45,418 |
| **Disjoint (10 s apart)** | 930 (284–340) | 5,397 (221–337) | 1,915 (231–301) | 3,944 (324–546); 2,854 in 8 flagged matches | 9,473 (241–387) |
| Disjoint, strict (≥18 observed) | 930 | 883 | 1,915 | 3,944 | 1,355 |
| Disjoint, near-ball observed* | n/a | 4,867 | n/a | n/a | 6,895 |

\* ≥90% of window frames have ≥80% of the players within 15 m of the ball observed. This is the sensible
adequacy criterion for PFF and SkillCorner; the ≥18-observed criterion removes ~90% of both.

Temporal dependence is strong. Median gap between on-ball events is 1.4–2.1 s (3.0 s SkillCorner) and
76–92% of gaps are under 5 s, so consecutive event-anchored 5 s windows overlap by most of their length. The
honest unit is the match, then the possession chain, not the window.

Possession and match boundaries: periods are explicit in every provider (separate files, `period`,
`GameSection`). Possession chains are provider-annotated in SkillCorner (phases of play), PFF
(`sequence`, 31 of 33 matches) and IDSSE (`BallPossessionPhase` on events), and derivable elsewhere. Stoppage
detection varies (§2). Cross-provider chain counts are **not** comparable because definitions differ.

### 6.2 Next-action labels

Events per match (all types) and mapped classes. Only on-ball classes count as "next action".

| | Pass (incl. cross; SoccerTrack-v2 also throw-ins and free kicks) | Shot | Carry/dribble | Other | Source field | Annotated or inferred |
|---|---|---|---|---|---|---|
| Metrica | 961/match | 23 | 465 (**Game 3 only**) | – | event `Type` | annotated |
| SkillCorner | 804 | 26 | **none** | 74 possession-loss, 17 clearance, 15 other | `player_possession.end_type` | annotated; this is *what ends the possession*, not a separate carry class |
| IDSSE | 866 | 24 | **none** | 243 `OtherBallAction` (touch) | `Play/Pass/Cross`, `ShotAtGoal` | annotated; timing jittery |
| SoccerTrack-v2 | 1,140 | 31 | **826 `DRIVE`** | 3 | BAS label | annotated; ball event-anchored; amateur |
| PFF | 1,071 | 22 | 13 `CARRY` (**too sparse**) | 177 duels, 45 clearances, 59 other, 687 initial touches | `possessionEventType` | annotated; exact sync |

Consequences:

- **A pass / shot / "other on-ball" label is supportable in all five.** The class balance is extreme:
  shots are 1–3% of on-ball events, so a log-loss/Brier comparison on the shot class alone needs the pooled
  count (SkillCorner 526, PFF 740 over all matches, IDSSE 171).
- **"Carry or dribble" cannot be a general target.** It is a labelled class only in SoccerTrack-v2 and
  Metrica Game 3. PFF `CARRY` is 13 per match; SkillCorner/IDSSE have no carry event. Inferring it from
  tracking would be an invented label, so don't.
- **Event timing** (share of on-ball events with the actor ≤1.5 m from the ball at the stated time):
  Metrica 97%, PFF 93%, SkillCorner 63% (93% ≤3 m, constant +0.2 s), SoccerTrack-v2 62%/89% (quantization),
  IDSSE 30%.
- **Anchor leakage.** If the window ends at an event's time, the model knows "an action begins now" and the
  ball is at the actor's feet. That is a mild leak of timing, not of class. If anchors are on a time grid and
  the label is "the next on-ball event within H seconds", you condition on a future event happening. Either is
  workable; pick one and state it. The effective sample size is the number of distinct labelled events
  (roughly 940–2,430 events per match depending on provider), not the number of grid anchors.
- **Usable events** (window coverage satisfied, ≥20 players, ball present, in play): SkillCorner passes
  13,450/16,072; PFF 25,871/35,337 (15,119/35,146 with near-ball players observed); IDSSE 4,698/6,062;
  SoccerTrack-v2 9,966/11,401 passes and 7,533/8,255 drives; Metrica 2,356/2,884.

### 6.3 Possession-chain outcomes

Derived chain = run of consecutive on-ball events by one team, split on a team change or a >10 s gap
(an adapter-independent definition so providers can be compared cautiously). Per match, mean:

| | Chains | Shot in chain | Followed ≤10 s by opponent on-ball event | Ball advanced ≥10 m (attack-normalized) | Tracking ball known at both ends |
|---|---|---|---|---|---|
| Metrica | 243 | 10.4% | 62% | 47.5% | 99.5% |
| SkillCorner | 243 | 10.1% | 65% | 39.0% | 98.7% |
| IDSSE | 403 | 6.1% | 77% | 26.6% | 100% |
| SoccerTrack-v2 | 316 | 9.4% | 76% | 35.9% | 100% |
| PFF | 294 | 7.1% | 72% | 29.6% | 82.7% |

- **Turnover/retention.** Derived from event order (inferred). Directly annotated: SkillCorner
  `team_possession_loss_in_phase` (45% of 442 phases per match), IDSSE `PossessionChange` on duels, PFF
  possession `sequence` boundaries, SoccerTrack-v2 per-frame `ballStatus` (8 matches).
- **Shot generation.** Directly annotated in SkillCorner (`lead_to_shot` 9.8% of phases, `lead_to_goal`
  1.1%) and as events elsewhere.
- **Territorial advancement.** Not annotated anywhere; computed from tracked ball x at chain start/end,
  attack-normalized with the deepest-player rule. SkillCorner's phase rows also have `x_start/x_end`.
- **Leakage.** All three outcomes use only frames after the anchor, so they can be computed without touching
  the query. The danger is the opposite direction: provider flags (`lead_to_shot`, `end_type`, event
  boundaries) are future-informed and must stay out of the retrieval features.
- Chain definitions differ in granularity (IDSSE yields 403 chains/match with median length 2; SkillCorner 243
  with median 2.4), so absolute rates are not comparable across providers.

## 7. Compatibility and recommendation (request items 5 and 6)

| Dimension | Incompatibility | Handling |
|---|---|---|
| Frame rate | 10 / 25 / 29.97 Hz | Interpolate by timestamp to a shared 5 Hz grid (25 Hz → every 5th; 10 Hz → every 2nd; 29.97 Hz needs interpolation). 5 s = 25 frames. A 5 Hz grid is also the effective update rate of SoccerTrack-v2. |
| Coordinates | Metrica `[0,1]` corner; rest metric centre | Metrica rescale; rest unchanged. |
| Attack direction | Declared only in SkillCorner/PFF/Metrica G3/IDSSE kickoff; ET flips | Deepest-player rule, validated (§3). |
| Identity / roles | provider ID / jersey+roster / anonymous column | Not needed if matching is permutation-invariant; roles only differ in granularity. |
| Visibility | observed vs estimated vs extrapolated vs quantized, all different semantics | Keep a per-player quality mask; restrict to near-ball or high-quality windows. **This is the dominant incompatibility.** |
| Ball provenance | observed / carrier-snapped / event-anchored / dead-ball NaN | Provider-specific ball rules (§4). |
| Event taxonomy | 5 incompatible vocabularies | Map only to {pass, shot, other-on-ball}; carry is not mappable. |
| Event/tracking sync | 97% … 30% within 1.5 m | Per provider offset, never pooled. |
| Possession | per-frame carrier (SC), team code (IDSSE, ST), event-only (PFF, Metrica) | Do not mix annotated and inferred possession in one corpus. |

**One provider or many?** One, first. Reasoning, weighted toward reliability:

- **IDSSE** has the best tracking (all 22 observed, independent ball, 25 Hz, alive flag, possession code), but
  7 matches, no carry class, and event timing too jittery for event-anchored next-action labels. It suits
  **possession-chain outcomes from tracking-native flags** and as a clean-observation sensitivity check.
- **PFF** has the largest corpus and exact event sync, but only 53% of in-play player-frames are observed, the
  default smoothed ball is carrier-snapped, and carries are absent. Good for replication; needs a
  near-ball-observed filter and a raw-vs-smoothed decision.
- **SkillCorner** is the best compromise: per-frame carrier, annotated possession/phase outcomes, 20 matches,
  independent ball (92% observed in play), constant sync offset, 92.5% of near-ball players observed. Its cost
  is 10 Hz and heavy extrapolation away from the ball (36% of in-play player-frames), which is why the comparison must
  be restricted to the near-ball neighbourhood.
- **SoccerTrack-v2** should wait: 1 m quantization, ball built from future events, 2 matches without
  possession/out flags, 1 unsynchronized match, amateur domain. **Metrica** is a smoke-test fixture only.

## 8. Experimental feasibility (request item 6)

The request ends at "Evaluate whether we have sufficient data to: Construct historical examples" (the message
was cut off). I assumed the remaining items are: build a retrieval index, retrieve k neighbours, and evaluate
Brier/log-loss on held-out matches.

- **Construct examples: yes.** SkillCorner gives ≈4,900 disjoint near-ball-adequate windows (≈36,900 overlapping)
  and ≈18,700 labelled possessions; PFF ≈6,900 disjoint (45,400 overlapping) and ≈72,000 events.
- **Retrieve k neighbours from other matches: yes.** Hold out whole matches; the pool is the other matches
  of the same provider. With 20 matches a 5-fold split holds out 4 matches (≈3,700 possessions) per fold.
- **Evaluate with Brier/log-loss: yes for pass/shot/other and for turnover/shot-generation/advancement; no
  for carry.** Shots are rare (≈1–3% of next actions), so report a calibrated 3-class result and treat the shot
  class separately with its pooled count (SkillCorner 526). Use a match-clustered paired bootstrap; the
  between-match variance is unmeasured and is the main unknown for statistical power. I have not estimated
  effect sizes and make no power claim.
- **Fair three-way comparison: possible, under these rules.**
  1. Approaches 2 and 3 consume the **same** per-frame position arrays and the same player subset
     (near-ball neighbourhood, same masks). Interaction terms are computed from those positions only.
     Never use provider interaction columns (SkillCorner `passing_option`, pressure, `off_ball_run`).
  2. Ball-only (StratAlign-style) uses the ball channel only. For SoccerTrack-v2 or PFF-smoothed this channel is
     not independent of players/events (§4), another reason to avoid them first.
  3. Permutation-invariant matching must run **after** masking, with the same assignment solver for 2 and 3.
  4. Retrieval windows must use frames strictly before the anchor; no non-causal smoothing across the anchor.
  5. Match the number of retrieved neighbours and the normalization (attack-normalized coordinates,
     deepest-player rule) across methods.

**Gating checks before any implementation** (each is a small, falsifiable test):

1. SkillCorner: with the +0.2 s offset, ≥90% of `player_possession` starts have the carrier within 3 m of the
   ball, in all 20 matches. (Currently 93% overall; per-match minimum 90%.)
2. Show that restricting to near-ball-observed windows leaves enough examples per class (>30 shots per
   fold).
3. PFF: decide raw vs smoothed using the carrier-accuracy gap (97% vs 74%) and rerun the whole pipeline under
   both.
4. IDSSE: before using any event-anchored label, test a tracking-based re-timing of events and confirm ≥85% of
   passes have the actor within 1.5 m afterwards. Otherwise restrict IDSSE to chain-level labels.
5. Verify SkillCorner extrapolated-vs-detected positions do not drive the result: repeat with only detected
   players inside 15 m.

## 9. Not verified / limits

- Window coverage thresholds (95%/90%/80%, ≥20 players, ≥18 observed, 15 m / 80% near-ball) are my choices.
- In-play for PFF is approximated from `OUT` events; for SoccerTrack-v2 matches `132831`/`132877` and for all
  matches without a flag it is "always in play", which inflates their window counts.
- IDSSE possession-code meaning (1 = home, 2 = away) and SoccerTrack-v2 status decoding are inferred from
  count/agreement matches, not provider documentation.
- Derived chain outcome rates are definition-dependent and not comparable across providers.
- Event/tracking sync was measured by actor-to-ball distance, which is circular where the provider snaps or
  builds the ball from events (PFF smoothed, SoccerTrack-v2, part of Metrica).
- Provider velocity channels (IDSSE `S/D/A`, PFF `speed`) were not cross-checked against finite differences.
- `kloppy` was not used. No other provider documents were consulted beyond what is in `data/raw`.

## Reproduce

```bash
uv venv .venv && uv pip install --python .venv/bin/python numpy pandas
cd scripts/feasibility
../../.venv/bin/python st_parse.py        # SoccerTrack-v2 GSR -> pickles (~1 min on 6 cores)
../../.venv/bin/python st_raw.py          # optional: SoccerTrack-v2 raw tracker box (only for the §4.1 checks)
../../.venv/bin/python run_cache.py       # PFF / SkillCorner / IDSSE -> pickles (~10 min, several GB)
../../.venv/bin/python run_all.py         # tracking, windows, sync -> results_all.json
../../.venv/bin/python labels.py          # labels and chains -> results_labels.json
../../.venv/bin/python extra.py; ../../.venv/bin/python extra2.py; ../../.venv/bin/python extra3.py
../../.venv/bin/python sync_event.py; ../../.venv/bin/python nearball.py; ../../.venv/bin/python lagscan.py
```

`extra.py` (carrier accuracy, possession-flag agreement, Metrica ball semantics), `extra2.py` (speed noise,
event-anchored window counts), `extra3.py` (near-ball observed adequacy), `sync_event.py` and `lagscan.py`
(event/tracking offsets) each write one `results_*.json`; the copies used for this report are in
`docs/feasibility_results/`. The SoccerTrack-v2 raw-vs-GSR clock offsets (§4.1) and the PFF smoothed-ball
snap rate (§4.3) were one-off checks run interactively and are not scripted.

Outputs and caches go to `data/interim/feasibility/` (git-ignored; override with `P4A_WORK`).
