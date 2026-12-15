# Features

Code: `src/core/domain/distance_similarity_functions/features/`.

The distances are composed of features. A feature is one number per frame of a situation, such
as the ball's x or the pressure on the ball carrier. Features that a distance compares together
form a group. Each group is a folder and each feature is a file in it:

```
features/
  base.py            Feature, FeatureGroup, group_features, feature_columns
  frames.py          Frames: what several features share, computed once per situation
  scales.py          the physical ranges features are divided by
  pitch_geometry.py  the attacked goal and the touchlines
  ball_position/     ball_x.py, ball_y.py
  team_centroids/    att_centroid_x.py, att_centroid_y.py, def_centroid_x.py, def_centroid_y.py
  ...
```

## A feature

`Feature` is the base class. A subclass has:

- `name`;
- `values(frames)`, its value in every frame, as a (T,) array, NaN where it is undefined;
- `scale`, the physical range a distance divides it by, unless the distance sets its own;
- `mirrored`, whether a left-right reflection negates it (the y coordinates and y velocities,
  D29);
- `always_defined`, which is `False` for features that are NaN in some frames: the carrier
  features without a carrier, and the velocities before their lag.

`values` reads a `Frames`, the situation's tracking with the steps several features share. That
includes the observed players of each team, the outfield players, the team centroids, every
player's distance to the ball, the ball carrier and the velocities. Each step is computed the
first time a feature asks for it and then reused. `validated_frames` checks the possessing team
and the ball before it builds one. The player checks (`MissingPlayerObservationError`) run when
a feature first reads the players.

## Groups

| Group | Features | Scale | Used by |
|---|---|---|---|
| `ball_position` | `ball_x`, `ball_y` | 105, 68 m | `multi_agent`, `interaction`, `end_state` |
| `team_centroids` | `att_centroid_x/y`, `def_centroid_x/y` (outfield players) | 105, 68 m | `multi_agent`, `interaction`, `end_state` |
| `team_compactness` | `att_compactness`, `def_compactness` | 62.6 m (half the pitch diagonal) | `multi_agent`, `interaction`, `end_state` |
| `team_extent` | `att_width`, `def_width`, `att_depth`, `def_depth` | 68, 105 m | `multi_agent`, `interaction`, `end_state` |
| `defensive_line` | `def_deepest_outfield_x` | 105 m | `multi_agent`, `interaction`, `end_state` |
| `defensive_pressure` | `pressure` | 10 m | `interaction`, `end_state` |
| `offensive_support` | `support_nearest`, `support_mean3` | 20 m | `interaction`, `end_state` |
| `closing_speed` | `closing_speed` | 10 m/s | `interaction`, `end_state` |
| `carrier_status` | `carrier_assigned` | 1 | `end_state` (`interaction` compares the carrier as a flag) |
| `ball_motion` | `ball_velocity_x/y`, `ball_speed` | 20 m/s (a firm pass) | `end_state` |
| `pitch_context` | `goal_distance`, `goal_angle`, `touchline_distance` | 105 m, π/2 rad, 68 m | `end_state` |
| `attacking_line` | `att_most_advanced_x` | 105 m | `end_state` |
| `team_motion` | `att_centroid_velocity_x/y`, `def_centroid_velocity_x/y` | 10 m/s (a player's sprint) | `end_state` |
| `around_ball_context` | `nearest_defender_distance`, `nearest_attacker_distance` | 10 m | `end_state` |
| | `defenders_within_5m`, `defenders_within_10m`, `attackers_within_10m`, `defenders_goal_side`, `attackers_ahead_of_ball`, `defenders_in_shooting_cone` | 11 (the players in a team) | `end_state` |

Definitions: `docs/methods/multi_agent.md` (the first five groups), `docs/methods/interaction.md`
(the carrier groups) and `docs/methods/end_state.md` (the rest).

## The features `end_state` tried and left out

Section 5 of `docs/methods/end_state_development.md` scored features that `end_state` does not
use. Their code is kept here as features too, in groups no distance compares:

| Group | Features | Scale |
|---|---|---|
| `byline` | `byline_distance` (52.5 m minus ball x) | 105 m |
| `offside_line` | `offside_line_x` (the second-last defender, keeper included) | 105 m |
| `carrier_motion` | `carrier_velocity_x/y`, `carrier_speed` (the attacker nearest the ball) | 10 m/s |
| `ball_motion_over_1s` | `ball_velocity_1s_x/y` | 20 m/s |
| `team_motion_over_1s` | `att/def_centroid_velocity_1s_x/y` | 10 m/s |
| `ball_peak_speed` | `ball_peak_speed_1s`, `ball_peak_speed_so_far` | 20 m/s |
| `passing_lanes` | `open_passing_lanes`, `open_forward_passing_lanes`, `open_short_passing_lanes` (under 25 m) | 11 |
| `space_control` | `attacking_control_pitch`, `_final_third`, `_box`, `_near_ball` (15 m), `_ahead_of_ball` | 1 (a share) |
| `player_speed` | `att_mean_player_speed`, `def_mean_player_speed` | 10 m/s |
| `nearest_defender_position` | `nearest_defender_offset_x/y` (from the ball) | 10 m |
| `nearest_defenders` | `second_nearest_defender_distance`, `third_nearest_defender_distance`, `nearest_three_defenders_distance` | 10 m |
| `ball_start` | `start_ball_x/y`, `start_ball_speed`, `start_touchline_distance` | 105, 68 m, 20 m/s, 68 m |
| `relative_lines` | `offside_line_to_ball`, `most_advanced_beyond_offside_line` | 105 m |
| `ball_progress` | `ball_progress_x/y` (since the first frame), `ball_furthest_x` | 105, 68, 105 m |
| `box_presence` | `players_in_box` (both teams), `attackers_in_attacking_third` | 22, 11 |

**They are rebuilt from the log, not copied.** The experiments' code was not kept, and the log
describes each feature in a line, so these definitions fill its gaps with choices of their own:

- Passing lanes start at the ball. The attacker nearest the ball is the passer and has no lane,
  and a lane is open if no defender is within 2 m of the segment (the log's 2 m).
- Voronoi control divides the pitch into 1 m squares. A square belongs to the team of the
  player nearest its centre, keepers included, and ties go to the defenders. The penalty area
  is the Laws' 16.5 m box; "ahead of the ball" means a larger x than the ball's. With the
  ball beyond the last square's centre (on the goal line) no square is ahead of it, so
  `attacking_control_ahead_of_ball` is undefined there, and `space_control` is a group that can
  be undefined.
- Every feature uses only the frame it is computed for and earlier ones, like the others, so a
  "start" feature is the value at the situation's first frame (the first frame with a velocity,
  for `start_ball_speed`), and "over the window" means since the first frame.
- "Ball velocity over 1 s, and speed at the last frame" keeps only the velocity over 1 s:
  the speed at the last frame is `ball_speed` read at one frame instead of averaged over the
  last five, a choice of the distance, not a feature.

So an ablation run with them will not reproduce the log's numbers exactly. It tests the same
ideas.

On 270 Metrica and IDSSE situations, each takes under 0.4 ms per situation, except Voronoi
control: 12.5 ms per situation for the first of its five features, which compute it for every
frame, and well under 1 ms for the others, which reuse it.

## Scales

The scales of the first eight groups are the ones `multi_agent` and `interaction` divide by.
They come from pitch geometry for whole-pitch quantities and from local physical ranges for
the ball carrier's surroundings (`interaction.md`, "Normalisation"). The others follow the
same two rules, but no distance divides by them yet: `end_state` uses its own scales, the
spread of each feature over the corpus (`end_state.md`, "Scales"), which is the "unless the
distance sets its own" case: a config's scales (`docs/methods/distance_specs.md`).

## How a distance uses them

A distance's config lists the groups it compares, in the order of its feature columns, with a
weight each (`named_specs.py`, `docs/methods/distance_specs.md`):

- `multi_agent`: ball position, team centroids, compactness, extent, defensive line;
- `interaction`: those groups, then defensive pressure, offensive support, closing speed and the
  carrier status;
- `end_state`: all fourteen, averaged over the last frames.

`feature_columns(frames, features)` stacks the features' values as columns. A group's columns
become one term of a DTW distance's frame cost: an RMS term if the group is `always_defined`,
and otherwise an RMS term that counts only where both frames define it.

## Moving the features here did not change any result

The refactor (D50) kept every output identical. That held for `team_shape_features`,
`interaction_features` (also at a 3 m carrier distance and a 3-frame lag), `end_state_features`
(over 5 and 25 frames) and `end_state_trajectory` (over 5 frames and 1). On the 1,067 Metrica
and IDSSE situations of 2026-12-14 they were byte-for-byte equal to the code before, with the
same dtypes and the same errors. `multi_agent`, `interaction` (with and without the carrier
flag) and `end_state` (5 and 25 frames) gave the same distances and lower bounds from 40
queries to 200 candidates. The carrier features are now computed for all carrier frames at
once instead of in a loop over frames, so computing every feature for those situations took
2.9 s instead of 6.8 s.
