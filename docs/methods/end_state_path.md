# End-state path distance

Code: `src/core/domain/distance_similarity_functions/end_state_path.py` (`EndStatePathDistance`).
It is not an evaluation method yet.

`end_state` (`docs/methods/end_state.md`) compares the last 0.2 s of two situations, with 37
features each divided by its spread over the corpus. This distance uses the same 37 features
but is built like `multi_agent` and `interaction` (`docs/methods/multi_agent.md`,
`docs/methods/interaction.md`): every frame gets its own features, they are scaled and grouped
the way those two distances scale and group theirs, and one DTW aligns the two situations.
`end_state` gets the frame-by-frame comparison, and `interaction` gets every feature
`end_state` adds.

## Features of one frame

`end_state_frames` returns, for every frame, the end-state features of that frame alone, not
averaged over the last frames. It is `end_state_trajectory` with `state_frames = 1`. The
velocities are backward differences over `VELOCITY_LAG_FRAMES` (0.2 s), as in `end_state`, so
they are undefined in the first 5 frames. The carrier features are undefined in frames without
a carrier within 2 m of the ball.

## Scales

The features `multi_agent` and `interaction` already have keep their scales: pitch geometry for
the ball and team shape (x ÷ 105 m, y ÷ 68 m, compactness ÷ 62.6 m), local ranges for the
carrier (pressure 10 m, support 20 m, closing speed 10 m/s). The 20 features only `end_state`
has follow the same two rules. Whole-pitch quantities are divided by pitch geometry, and
quantities near the ball by a physical range:

| Features | Divisor | Reason |
|---|---|---|
| `ball_velocity_x/y`, `ball_speed` | 20 m/s | a firm pass |
| `goal_distance`, `att_most_advanced_x` | 105 m | x-like, as in `multi_agent` |
| `touchline_distance` | 68 m | y-like, as in `multi_agent` |
| `goal_angle` | π/2 rad | its range on the pitch |
| `att/def_centroid_velocity_x/y` | 10 m/s | a player's top sprint (`interaction`'s closing-speed scale), so a bound on a centroid's speed |
| `nearest_defender_distance`, `nearest_attacker_distance` | 10 m | `interaction`'s pressure range |
| `defenders_within_5m`, `defenders_within_10m`, `attackers_within_10m`, `defenders_goal_side`, `attackers_ahead_of_ball`, `defenders_in_shooting_cone` | 11 | the players in a team, their upper bound |

None of these scales was fitted to data. As a check on magnitudes, the medians of each
group's frame-pair cost (its RMS difference) over 20,000 random frame pairs, from 600 random
situations of the Metrica and IDSSE matches (2026-12-14), are:

| group | median | | group | median |
|---|---|---|---|---|
| ball | 0.33 | | ball_motion | 0.32 |
| centroids | 0.19 | | ball_geometry | 0.22 |
| compactness | 0.06 | | attacking_line | 0.14 |
| extent | 0.13 | | team_motion | 0.17 |
| defensive_line | 0.13 | | nearest_players | 0.42 |
| pressure | 0.44 | | players_near_ball | 0.12 |
| support | 0.24 | | goal_side | 0.22 |
| closing_speed | 0.22 | | | |

The new groups (right) fall in the same range as the groups of `multi_agent` and
`interaction` (left), whose numbers agree with those in `docs/methods/interaction.md`.

## Groups and weights

| Weights | Groups |
|---|---|
| `FeatureWeights` (`multi_agent`) | ball, centroids, compactness, extent, defensive_line |
| `InteractionWeights` (`interaction`) | pressure, support, closing_speed, carrier_status |
| `EndStatePathWeights` | ball_motion (ball velocity and speed), ball_geometry (goal distance and angle, touchline distance), attacking_line (most advanced attacker), team_motion (centroid velocities), nearest_players (nearest defender and attacker to the ball), players_near_ball (the three counts within 5 and 10 m), goal_side (players beyond the ball, defenders in the shooting cone) |

Every weight is 1 by default, except `carrier_status`, which is 0, as in `interaction`.
`carrier_assigned` is therefore not compared by default. It masks the carrier groups instead.
None of the weights has been tuned.

## Distance

The frame cost is `interaction`'s: the weighted mean of the groups' RMS differences, where a
group that is undefined in either frame (the carrier groups without a carrier, ball_motion and
team_motion in the first 5 frames) adds neither cost nor weight to that frame pair. One banded
DTW (0.4 s band, `DEFAULT_WINDOW_FRAMES`) runs over this cost, and the score is the cost along
the path divided by the number of frames, as in the other DTW distances. It is mirror-invariant
(D29) through the six y features, takes `last_frames` and `cache` like `interaction`, and has
`lower_bounds_to` (`dtw/weighted_mean_bounds.py`).
