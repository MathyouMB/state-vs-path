# E4. Tactical feature exploration and ablation

**RQ4: Which tactical feature groups contribute to predictive validity, and how does their
contribution depend on the temporal representation?**

E4 compares feature groups under three temporal representations:

- **A, the current state:** compares only the final frame, and should use only what that
  frame shows.
- **B, the history-augmented state:** compares only the final frame, and may also use motion
  and summaries of the 5 s before it.
- **C, the full trajectory:** compares all 125 frames of the 5 s with DTW.

E4 was run once, and then configuration A was found to be wrong and run again. Both runs are
kept here:

| Folder | What it is |
|---|---|
| [`e4-no-a-correction/`](e4-no-a-correction/README.md) | E4 as first run (D59): A, B and C, development and test. **Its A is flawed.** Its B and C are the ones to use. |
| [`e4-a-correction/`](e4-a-correction/README.md) | The correction (D60): A run again as a strict single-frame state, compared with the B and C of the first run. Nothing in B or C is run again. |

Each folder has its own pre-registered `PROTOCOL.md`, its results, logs and the commands to
reproduce them. This page explains what went wrong and gives E4's results with the correction.

## What went wrong

A was meant to be the *current state*: what a single frame shows, with nothing from before it.
The first run broke that in two ways.

1. **It allowed motion.** A admitted the five current-motion groups (`ball_motion`,
   `team_motion`, `player_speed`, `carrier_motion`, `closing_speed`). Each is a velocity, and a
   velocity needs the 0.2 s of frames before the final one.
2. **It computed its features from the whole 5 s.** Each feature was computed over the whole
   situation, and then only the final frame was compared. That would be harmless if every
   feature were computed frame by frame. But the goalkeepers are found as the players deepest *on
   average over the situation*, and four groups (`team_centroids`, `team_compactness`,
   `team_extent`, `defensive_line`) leave the keepers out. So the frames before the final one
   could change those values at the final frame. The first protocol said this could not matter
   for a last-frame comparison; that was wrong.

**Which flaw mattered.**

- **The first is the one that changed the results.** With motion allowed, A's forward selection
  picked `team_motion` second, exactly as B's did. A and B therefore ended up as the same
  configuration, and the first run concluded that "the current state is as good as the
  history-augmented state". That was only true because A was not a pure current state.
- **The second hardly changes the numbers.** The keeper choice changed a final-frame value in 24
  of the 3,703 development situations (0.6%, by up to 8.1 m in attacking depth). On the test
  matches it moves the macro Brier skill by at most 0.0001.

**How it was fixed.** The corrected A (`instantaneous_state`) may use only the 19 instantaneous
groups, and computes every feature from the final frame alone. The distance configs say so with
`"feature_frames": 1`, which cuts each situation to its final frame before any feature is
computed, so the keepers are also found in that frame. Tests check that removing or rewriting
the earlier frames never changes a final-frame value. Forward selection was then run again from
`ball_position` alone, frozen, and tested once on the held-out matches, with E4's protocol
otherwise unchanged.

## The results with the correction

These are the numbers to cite for E4. A is the corrected run; B and C are the first run's,
unchanged.

### The selected representations

Forward selection starts from `ball_position` and adds a group only if it raises the macro Brier
skill by at least 0.001 with a match-level 95% interval above zero.

| | Selected groups | Features | Development (37 matches) | Test (36 matches) |
|---|---|---|---|---|
| **A: current state** (corrected) | `ball_position` + `around_ball_context` + `pitch_context` | 13 | 0.1462 | 0.1324 |
| **B: history-augmented state** | `ball_position` + `around_ball_context` + `team_motion` | 14 | 0.1474 | **0.1415** |
| **C: full trajectory** | `ball_position` + `around_ball_context` + `team_motion` | 14 | 0.1255 | 0.1094 |

The scores are macro Brier skill: the mean over next action, possession end and final-third
entry of 1 − Brier / base-rate Brier. Higher is better.

For reference on the test matches: the original ball method scores 0.0959, play2vec 0.0636, the
original multi-agent composition (E1's ball and team shape) 0.0953, and ball position alone at
the final frame 0.1059.

### The comparisons that matter

Differences in macro Brier skill on the test matches, with match-level 95% intervals:

| Comparison | Difference | What it says |
|---|---|---|
| B − A | **+0.009** [+0.002, +0.016] | a short motion term helps the state |
| A − C | **+0.023** [+0.013, +0.034] | even a strict single frame beats the trajectory |
| B − C, the same three groups | **+0.032** [+0.024, +0.040] | comparing one frame beats comparing the path |
| A, same groups at the final frame − along the trajectory | **+0.025** [+0.017, +0.033] | the same, for A's groups |
| A − ball position alone | **+0.027** [+0.020, +0.033] | the players around the ball add to the ball |
| A − the original multi-agent composition | **+0.037** [+0.027, +0.046] | |
| A − all 19 instantaneous groups | +0.003 [−0.010, +0.015] | three groups are as good as all of them |
| A + `team_motion` − A | **+0.011** [+0.005, +0.017] | B's motion group, added to A, closes the gap |
| A + the five historical summaries − A | −0.003 [−0.011, +0.005] | history adds nothing |

The per-target Brier and log-loss results, and every other comparison, are in the two folders'
READMEs and `results/test/comparisons.csv`.

### What E4 concludes, before and after the correction

| Finding of the first run | With the correction |
|---|---|
| Three groups are enough; they match the full representation. | **Holds.** The corrected A also stops at three groups, and ties all 19 instantaneous groups. |
| The current state beats the trajectory, whatever the features. | **Holds, more strongly.** A strict single-frame state, with no information from before its frame, still beats the trajectory: the same groups gain 0.025 to 0.033 at one frame, for every composition with player information. |
| Historical summaries add nothing. | **Holds** in both A and B. |
| Team information helps only as a state. | **Holds.** |
| The current state (A) is as good as the history-augmented state (B). | **Wrong.** They were equal only because the flawed A could use motion. The strict state is 0.009 behind B, mostly in the log-loss of next action and possession end. |

**In one sentence:** the best representation is the current state plus the teams' current
motion (B's three groups: the ball, the players around it and each team's velocity over the
last 0.2 s), compared at one frame without DTW. On the test matches, B scores 0.1415, the strict
state A 0.1324, and the trajectory C 0.1094.

These results measure how well each representation forecasts outcomes (predictive validity). They
do not measure tactical similarity as a coach would judge it.

## The folders were moved

Both runs were made with the folders at `experiments/e4/` (now `e4-no-a-correction/`) and
`experiments/e4-a-correction/` (now `e4-a-correction/`). They were moved here afterwards, and
only the READMEs and the code's references were updated. The pre-registered `PROTOCOL.md` files
and the result records (`frozen.json`, `run*.json`) are left exactly as they were committed, so
some paths and branch names in them are the old ones.
