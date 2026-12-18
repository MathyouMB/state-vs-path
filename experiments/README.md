# Experiments: key results

The headline numbers of each experiment. Methods, commands and caveats are in each experiment's
own README.

- **Data:** 73 matches (Metrica 2, IDSSE 7, PFF 64), 7,415 situations, each the first 5 s of a
  possession.
- **Protocol:** leave one match out, k = 20. Lower Brier and log-loss are better.
- **Intervals:** 95% paired bootstrap over whole matches (D63). **Bold** means the interval
  excludes zero.
- **Base rate:** Brier 0.413 / 0.524 / 0.499 and log-loss 0.737 / 0.991 / 0.692 for next_action /
  possession_end / final_third.

## E1. Representation comparison ([README](e1/README.md))

| Target | Metric | base rate | play2vec | ball | ball + team shape |
|---|---|---|---|---|---|
| next_action | Brier | 0.413 | 0.399 | 0.385 | 0.385 |
| | log-loss | 0.737 | 0.745 | 0.718 | 0.723 |
| possession_end | Brier | 0.524 | 0.532 | 0.525 | 0.525 |
| | log-loss | 0.991 | 1.054 | 1.049 | 1.044 |
| final_third | Brier | 0.499 | 0.394 | 0.367 | 0.377 |
| | log-loss | 0.692 | 0.575 | 0.538 | 0.551 |

Ball + team shape − ball:

| Target | Brier | log-loss |
|---|---|---|
| next_action | +0.0001 [−0.0042, +0.0049] | +0.0043 [−0.0107, +0.0211] |
| possession_end | +0.0001 [−0.0048, +0.0048] | −0.0050 [−0.0235, +0.0128] |
| final_third | **+0.0096 [+0.0037, +0.0156]** | **+0.0135 [+0.0060, +0.0213]** |

## E2. Temporal window, with DTW ([README](e2/README.md))

Brier, ball / ball + team shape:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | 0.3852 / 0.3854 | 0.5248 / 0.5249 | 0.3672 / 0.3768 |
| 4 s | 0.3865 / 0.3845 | 0.5249 / 0.5244 | 0.3661 / 0.3718 |
| 3 s | 0.3856 / 0.3813 | 0.5235 / 0.5225 | 0.3641 / 0.3691 |
| 2 s | 0.3829 / 0.3795 | 0.5229 / 0.5202 | 0.3611 / 0.3676 |
| 1 s | 0.3816 / 0.3767 | 0.5214 / 0.5193 | 0.3610 / 0.3637 |
| 0.2 s | 0.3880 / 0.3710 | 0.5212 / 0.5147 | 0.3613 / 0.3569 |
| 1 frame | 0.3874 / 0.3686 | 0.5226 / 0.5144 | 0.3602 / 0.3561 |

Ball + team shape − ball, Brier:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | +0.0001 [−0.0042, +0.0049] | +0.0001 [−0.0048, +0.0048] | **+0.0096 [+0.0037, +0.0156]** |
| 4 s | −0.0020 [−0.0069, +0.0032] | −0.0006 [−0.0057, +0.0042] | **+0.0057 [+0.0000, +0.0116]** |
| 3 s | −0.0043 [−0.0096, +0.0012] | −0.0010 [−0.0067, +0.0046] | +0.0050 [−0.0007, +0.0107] |
| 2 s | −0.0035 [−0.0090, +0.0016] | −0.0027 [−0.0085, +0.0029] | **+0.0066 [+0.0008, +0.0122]** |
| 1 s | −0.0049 [−0.0112, +0.0011] | −0.0021 [−0.0077, +0.0037] | +0.0027 [−0.0031, +0.0082] |
| 0.2 s | **−0.0170 [−0.0220, −0.0117]** | **−0.0066 [−0.0118, −0.0013]** | −0.0044 [−0.0096, +0.0009] |
| 1 frame | **−0.0188 [−0.0241, −0.0137]** | **−0.0082 [−0.0139, −0.0025]** | −0.0041 [−0.0097, +0.0017] |

Log-loss, ball / ball + team shape:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | 0.7184 / 0.7227 | 1.0490 / 1.0440 | 0.5379 / 0.5514 |
| 4 s | 0.7178 / 0.7287 | 1.0452 / 1.0527 | 0.5346 / 0.5448 |
| 3 s | 0.7147 / 0.7154 | 1.0381 / 1.0558 | 0.5318 / 0.5410 |
| 2 s | 0.7088 / 0.7062 | 1.0447 / 1.0478 | 0.5275 / 0.5369 |
| 1 s | 0.7122 / 0.7013 | 1.0403 / 1.0505 | 0.5246 / 0.5323 |
| 0.2 s | 0.7235 / 0.6954 | 1.0401 / 1.0451 | 0.5240 / 0.5221 |
| 1 frame | 0.7180 / 0.6880 | 1.0464 / 1.0411 | 0.5225 / 0.5213 |

Ball + team shape − ball, log-loss:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | +0.0043 [−0.0107, +0.0211] | −0.0050 [−0.0235, +0.0128] | **+0.0135 [+0.0060, +0.0213]** |
| 4 s | +0.0110 [−0.0058, +0.0271] | +0.0075 [−0.0111, +0.0243] | **+0.0102 [+0.0036, +0.0173]** |
| 3 s | +0.0007 [−0.0148, +0.0169] | **+0.0177 [+0.0018, +0.0337]** | **+0.0092 [+0.0021, +0.0163]** |
| 2 s | −0.0026 [−0.0178, +0.0124] | +0.0032 [−0.0154, +0.0212] | **+0.0094 [+0.0026, +0.0163]** |
| 1 s | −0.0109 [−0.0291, +0.0057] | +0.0102 [−0.0048, +0.0277] | **+0.0077 [+0.0004, +0.0149]** |
| 0.2 s | **−0.0281 [−0.0440, −0.0123]** | +0.0050 [−0.0144, +0.0239] | −0.0019 [−0.0083, +0.0045] |
| 1 frame | **−0.0300 [−0.0447, −0.0152]** | −0.0054 [−0.0266, +0.0152] | −0.0012 [−0.0080, +0.0060] |

![E2, next action](figures/e2_next_action.png)
![E2, possession end](figures/e2_possession_end.png)
![E2, final third](figures/e2_final_third.png)

## E3. DTW ablation ([README](e3/README.md))

Change in Brier from removing DTW (no DTW − DTW), ball / ball + team shape:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | +0.0009 / +0.0005 | −0.0008 / +0.0005 | +0.0028 / +0.0003 |
| 4 s | +0.0012 / −0.0002 | +0.0004 / +0.0001 | +0.0025 / +0.0006 |
| 3 s | +0.0007 / +0.0003 | −0.0006 / +0.0004 | +0.0010 / +0.0002 |
| 2 s | +0.0026 / +0.0000 | +0.0007 / +0.0001 | +0.0025 / +0.0002 |
| 1 s | +0.0025 / +0.0000 | +0.0010 / +0.0000 | −0.0006 / +0.0000 |
| 0.2 s | +0.0001 / +0.0000 | +0.0000 / +0.0000 | −0.0001 / +0.0000 |
| 1 frame | 0 / 0 | 0 / 0 | 0 / 0 |

Change in log-loss from removing DTW (no DTW − DTW), ball / ball + team shape:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | +0.0030 / +0.0011 | −0.0059 / +0.0022 | +0.0032 / +0.0005 |
| 4 s | +0.0064 / −0.0006 | −0.0012 / −0.0006 | +0.0031 / +0.0008 |
| 3 s | +0.0054 / −0.0001 | −0.0022 / −0.0002 | +0.0013 / +0.0004 |
| 2 s | +0.0053 / −0.0004 | −0.0018 / +0.0006 | +0.0028 / +0.0003 |
| 1 s | +0.0065 / +0.0000 | +0.0027 / +0.0000 | −0.0007 / +0.0000 |
| 0.2 s | −0.0003 / +0.0000 | +0.0002 / +0.0000 | −0.0001 / +0.0000 |
| 1 frame | 0 / 0 | 0 / 0 | 0 / 0 |

![E3, next action](figures/e3_next_action.png)
![E3, possession end](figures/e3_possession_end.png)
![E3, final third](figures/e3_final_third.png)

Ball + team shape − ball without DTW, Brier:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | −0.0002 [−0.0044, +0.0039] | +0.0013 [−0.0034, +0.0059] | **+0.0071 [+0.0016, +0.0130]** |
| 4 s | −0.0033 [−0.0082, +0.0019] | −0.0008 [−0.0056, +0.0040] | +0.0039 [−0.0017, +0.0098] |
| 3 s | −0.0047 [−0.0101, +0.0006] | +0.0001 [−0.0053, +0.0055] | +0.0042 [−0.0017, +0.0100] |
| 2 s | **−0.0061 [−0.0112, −0.0013]** | −0.0033 [−0.0091, +0.0020] | +0.0043 [−0.0017, +0.0098] |
| 1 s | **−0.0075 [−0.0131, −0.0021]** | −0.0031 [−0.0086, +0.0027] | +0.0033 [−0.0025, +0.0087] |
| 0.2 s | **−0.0171 [−0.0222, −0.0117]** | **−0.0066 [−0.0118, −0.0013]** | −0.0044 [−0.0096, +0.0008] |
| 1 frame | **−0.0188 [−0.0241, −0.0137]** | **−0.0082 [−0.0139, −0.0025]** | −0.0041 [−0.0097, +0.0017] |

Ball + team shape − ball without DTW, log-loss:

| Window | next_action | possession_end | final_third |
|---|---|---|---|
| 5 s | +0.0024 [−0.0124, +0.0176] | +0.0031 [−0.0143, +0.0187] | **+0.0108 [+0.0040, +0.0182]** |
| 4 s | +0.0040 [−0.0132, +0.0204] | +0.0082 [−0.0101, +0.0245] | **+0.0079 [+0.0012, +0.0149]** |
| 3 s | −0.0047 [−0.0200, +0.0109] | **+0.0197 [+0.0034, +0.0361]** | **+0.0083 [+0.0012, +0.0156]** |
| 2 s | −0.0083 [−0.0217, +0.0057] | +0.0056 [−0.0119, +0.0227] | +0.0069 [−0.0002, +0.0138] |
| 1 s | **−0.0174 [−0.0330, −0.0034]** | +0.0075 [−0.0095, +0.0254] | **+0.0084 [+0.0009, +0.0153]** |
| 0.2 s | **−0.0278 [−0.0437, −0.0124]** | +0.0048 [−0.0146, +0.0235] | −0.0018 [−0.0082, +0.0046] |
| 1 frame | **−0.0300 [−0.0447, −0.0152]** | −0.0054 [−0.0266, +0.0152] | −0.0012 [−0.0080, +0.0060] |

## E4. Feature groups by temporal representation ([README](e4/README.md))

Macro Brier skill (mean over the three targets of 1 − Brier / base-rate Brier; higher is better).
A is the corrected run (D60); B and C are the first run's (D59).

| Representation | Selected groups | Features | Dev (37) | Test (36) |
|---|---|---|---|---|
| A: current state | `ball_position` + `around_ball_context` + `pitch_context` | 13 | 0.1462 | 0.1324 |
| B: history-augmented state | `ball_position` + `around_ball_context` + `team_motion` | 14 | 0.1474 | 0.1415 |
| C: full trajectory (DTW) | `ball_position` + `around_ball_context` + `team_motion` | 14 | 0.1255 | 0.1094 |

Reference methods, test: ball 0.0959, play2vec 0.0636, ball + team shape (E1) 0.0953, ball
position at the final frame 0.1059.

Differences in macro Brier skill, test:

| Comparison | Difference |
|---|---|
| B − A | **+0.009 [+0.002, +0.016]** |
| A − C | **+0.023 [+0.013, +0.034]** |
| B − C (same groups) | **+0.032 [+0.024, +0.040]** |
| A's groups: final frame − trajectory | **+0.025 [+0.017, +0.033]** |
| A − ball position alone | **+0.027 [+0.020, +0.033]** |
| A − ball + team shape (E1) | **+0.037 [+0.027, +0.046]** |
| A − all 19 instantaneous groups | +0.003 [−0.010, +0.015] |
| A + `team_motion` − A | **+0.011 [+0.005, +0.017]** |
| A + five historical summaries − A | −0.003 [−0.011, +0.005] |

Each category added to ball position, change in macro Brier skill (development):

![E4, categories](figures/e4_categories_brier.png)

Each feature group added to ball position, Brier and log-loss:

![E4, feature groups, Brier](figures/e4_groups_brier.png)
![E4, feature groups, log-loss](figures/e4_groups_log_loss.png)

Forward selection (development):

![E4, forward selection](figures/e4_forward_selection.png)
