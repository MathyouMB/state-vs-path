# Multi-agent DTW distance

Config: `multi_agent` in `src/core/domain/distance_similarity_functions/named_specs.py` (`stratalign spec multi_agent`). Its features are
in `features/` (`docs/methods/features.md`).

## Input requirements

Canonical attacking direction (required, not checked): every situation must
already be normalised with `pitch_orientation.attacking_direction.normalize_window` so that the
team in possession attacks toward +x, in centre-origin metres. Goalkeepers,
the defensive line and all positional features are defined relative to that
direction; raw (unoriented) coordinates give wrong goalkeepers and misleading
distances without raising an error, because `Situation` does not record
whether it has been oriented.

Possession: `Situation` does not record which team has the ball, so the
possessing team ("Home" or "Away") is supplied per situation through
`possessing_teams`, keyed by `(match_id, situation_id)`. That team attacks;
the other defends. Home/away labels are never used to decide roles.

## Per-frame features (all in metres, in the canonical frame)

Goalkeepers: per team, the player with the most extreme mean x over the
situation toward its own goal (attackers: lowest x; defenders: highest x).
A spec that computes its features from the last frames alone
(`Dtw.feature_frames`, D60) takes the mean over those frames only, so with
one frame the keeper is the deepest player in it.
Every other observed player counts as outfield. Every feature is computed from
a team's set of positions, so player order and slot identity don't matter.

    ball_x, ball_y              ball position
    att_centroid_x/y            mean position of attacking outfield players
    def_centroid_x/y            mean position of defending outfield players
    att/def_compactness         mean distance of outfield players from their centroid
    att/def_width               outfield y-range (max y - min y)
    att/def_depth               outfield x-range (max x - min x)
    def_deepest_outfield_x      x of the defending outfield player nearest the
                                defenders' goal (+x): a simple proxy for how
                                high the back line sits (smaller x = higher).
                                Not the offside line, which is set by the
                                second-last defender counting the goalkeeper
                                and is also bounded by the ball and halfway line.

## Normalisation

Fixed min-max scales taken from pitch geometry, not fitted to data: x-like
features ÷ 105 m (pitch length), y-like features ÷ 68 m (pitch width), and
compactness ÷ 62.6 m (half the pitch diagonal, its geometric upper bound).
Each feature then spans roughly [-0.5, 0.5] or [0, 1].

## Distance

The features fall into groups (ball, centroids, compactness, extent = width and
depth, defensive line). For frames i of a and j of b, a group's cost is the RMS
difference of its normalised features. The frame cost is the weighted mean of
the group costs:

    cost(i, j) = sum_g w_g * rms_g(i, j) / sum_g w_g

DTW runs once over this combined cost (one shared alignment for every group),
with the same Sakoe-Chiba band as `ball` (default 10 frames). The
score is C / n, the mean normalised cost per frame (unitless, 0 = identical).

## Minimum tracking completeness (otherwise an error is raised; nothing is interpolated)

- The ball is observed in every frame.
- Each player slot is observed in every frame of the situation or in none of
  them (a slot seen in only some frames is rejected, e.g. mid-window dropout).
- Each team has at least MIN_PLAYERS_PER_TEAM fully observed players, i.e. a
  goalkeeper plus at least MIN_PLAYERS_PER_TEAM - 1 outfield players (the Laws
  of the Game minimum).
