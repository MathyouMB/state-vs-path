# Interaction-aware DTW distance

Config: `interaction` in `src/core/domain/distance_similarity_functions/named_specs.py` (`stratalign spec interaction`). Its features are
in `features/` (`docs/methods/features.md`).

It uses the `multi_agent` features plus local interactions around the ball carrier, all
in one DTW.

## Inputs

The same as `multi_agent`: situations already normalised to the canonical attacking
direction (possessing team attacks +x), and an external `possessing_teams` lookup
`(match_id, situation_id) -> "Home" | "Away"`. The same tracking-completeness rules apply (they
are enforced when the team-shape features are computed, `composed.shape_features`). Only frames inside the situation's own window are used.

## Ball carrier (provisional heuristic)

In each frame the carrier is the possessing-team player (goalkeeper included) nearest the ball,
*if* that player is within `max_carrier_distance` metres (default 2.0 m). Otherwise the frame is
**unassigned**: no one is confidently on the ball (typically a pass or a loose ball). Unassigned
frames get no interaction values (NaN); nothing is filled in.

## Interaction features per frame

Raw units; NaN where undefined.

| Feature | Unit | Definition |
|---|---|---|
| `pressure` | m | distance from the carrier to the nearest opponent (any opponent, goalkeeper included) |
| `support_nearest` | m | distance from the carrier to the nearest teammate |
| `support_mean3` | m | mean distance from the carrier to its 3 nearest teammates |
| `closing_speed` | m/s | rate at which the nearest opponent (at frame t) closes on the carrier (at frame t) |

Closing speed is

    -(d_t - d_{t-k}) / (time_t - time_{t-k})

where d is the distance between those *same two players* at each time and
k = `velocity_lag_frames` (default 5 = 0.2 s at 25 Hz). Positive means approaching, negative
means retreating. It is a backward difference only (causal), so it is undefined for the first k
frames.

All four are distances between players, so they don't depend on player order or on pitch
orientation.

## Normalisation: local, physically motivated scales

Each feature is divided by the range over which it is meaningful for the ball carrier's local
situation, not by the size of the pitch:

| Feature | Divisor | Reason |
|---|---|---|
| `pressure` | 10 m | an opponent more than ~10 m away is not pressing the carrier; ~2 s for a defender at ~5 m/s to close |
| `support_nearest`, `support_mean3` | 20 m | the range of a short, controlled pass; teammates beyond that are not immediate support. One shared scale keeps the support group's RMS meaningful in metres |
| `closing_speed` | 10 m/s | about one player's top sprint speed |

A first version used pitch-wide scales (125 m pitch diagonal and 20 m/s), which measured these
local quantities on a whole-pitch scale. A typical frame-pair difference then came to about 0.03
for pressure and support, roughly 10x smaller than ball (0.31) or centroids (0.18). With the
local scales they land at a similar size: pressure about 0.39, support about 0.22, closing speed
about 0.20 (medians over random frame pairs in the Metrica sample games). That is a check on
magnitudes; the scales were not fitted to the data or chosen to produce particular neighbours.

## Distance

Frame cost is a weighted mean of per-group RMS differences, as in `multi_agent`, over these
groups:

- multi-agent: ball, centroids, compactness, extent, defensive_line
- interaction: pressure, support, closing_speed, carrier_status

Carrier availability acts as a **validity mask**. A group whose value is undefined in either
frame (an unassigned frame, or the first k frames for closing speed) is dropped from that frame
pair's mean, and the remaining weights are renormalised; nothing is set to zero:

    cost(i, j) = sum_g w_g m_g(i,j) rms_g(i,j) / sum_g w_g m_g(i,j)

where m_g(i,j) = 1 if group g is defined in both frames. The multi-agent groups are always
defined, so the denominator is never zero.

`carrier_status` (1 for assigned frames, 0 otherwise; cost 1 when exactly one of the two frames
has a carrier) is an optional extra group with default weight 0. The diagnostics showed that at
weight 1 it outweighed every graded interaction feature: it rewarded matching *when* a carrier
exists rather than *what* the carrier faces. It is kept for ablation.

One DTW alignment runs over this combined cost (Sakoe-Chiba band, default 10 frames, same as
`ball`). Score = C / n, unitless.

A situation with no assigned frames is still comparable: its interaction groups simply never
contribute. (In the Metrica sample games every valid situation has assigned frames at 2 m.)

Default weights: every group 1.0 except `carrier_status` 0.0. These are provisional and untuned.
