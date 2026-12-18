# Distance specs: the distances as data

Code: `src/core/domain/distance_similarity_functions/composed.py` (the platform),
`spec_mapping.py` (configs), `named_configs/` (the named distances' configs) and `named_specs.py`
(their specs).

Every hand-built distance is a `DistanceSpec`, data that says which features it compares and how.
`distance_from_spec(spec, possessing_teams)` turns a spec into a distance. One engine
(`ComposedDistance`) does everything the distances used to do each in their own way:

- checking the tracking;
- computing and scaling the features (`features/`, `docs/methods/features.md`);
- mirror invariance (D29) and caching;
- the per-pair reference distance (`__call__`) and the batched one (`distances_to`);
- the lower bounds.

`ball`, `multi_agent`, `interaction` and `end_state` are each a config in `named_configs/`, one
file each, typed by `named_configs/config_types.py` (`DistanceConfig` and the types of its parts,
each the JSON object it describes) and with every number a named constant: a feature's physical
scale (`PITCH_LENGTH_M`, `PRESSING_RANGE_M`, …), the DTW band (`DEFAULT_WINDOW_FRAMES`), the
end-state frames (`STATE_FRAMES`), the shared weights and units (`named_configs/settings.py`) or
`end_state`'s fitted spreads and fills (`named_configs/end_state_fit.py`). `NAMED_CONFIGS` holds
them by name, and `named_specs.py` reads them into specs (`NAMED_SPECS`) by the same reader as a config file; no
distance has a module or a class of its own (D54). `named_distance(name, teams)` builds one, and
`spec_with` changes a spec's settings in code. An ablation is another config.

## What a spec says

| Field | Meaning | Default |
|---|---|---|
| `name` | what the distance is called | |
| `groups` | the feature groups compared, each with a weight (`WeightedGroup`), in column order | |
| `time` | `Dtw(band_frames, last_frames)`: every frame (or the last `last_frames`), aligned by DTW within the band; or `EndState(frames)`: one state per situation, each feature averaged over the last `frames` frames | `Dtw(10)` (0.4 s, every frame) |
| `frame_cost` | `"weighted_rms"`: the weighted mean of the groups' RMS differences; `"euclidean"`: the Euclidean distance over every feature (the weights play no part) | `"weighted_rms"` |
| `scales` | divisors by feature name, instead of each feature's own physical `scale` | none |
| `undefined_values` | for an end state: the value a feature takes when it is undefined in all of the last frames | none |
| `flag` | `FrameFlag(feature, weight)`: a 0/1 feature compared as a flag; frames whose flags differ add `weight` to the cost | none |
| `mirror_invariant` | compare the query and its left-right reflection, keep the nearer (D29) | true |
| `max_carrier_distance`, `velocity_lag_frames` | how near the ball a carrier must be, and the lag of the velocities | 2 m, 5 frames (0.2 s) |

From these the engine derives:

- what it needs tracked (`tracking`): the ball only if it reads nothing but the ball position,
  and otherwise both teams too;
- the mirror columns: the features marked `mirrored`;
- the cost terms: one per group with a weight above 0. A group is an RMS term if it is always
  defined, and otherwise an RMS term that counts only where both frames define it;
- the lower bound: `lower_bounds` when every term is always active, and `weighted_mean_bounds`
  when terms can drop out or a flag is compared.

## The four named distances

| | groups | time | frame cost | scales | other |
|---|---|---|---|---|---|
| `ball` | ball position | DTW | Euclidean | 1 (metres) | needs no player tracking |
| `multi_agent` | ball position, team centroids, compactness, extent, defensive line | DTW | weighted RMS | physical | |
| `interaction` | `multi_agent`'s, then defensive pressure, offensive support, closing speed, carrier status | DTW | weighted RMS | physical | carrier status at weight 0, compared as a flag |
| `end_state` | all 14 groups | end state, 5 frames | Euclidean | corpus spreads | fill values for the 4 carrier features |

## Config files

A spec can be written as JSON, a distance config file (`spec_mapping.py`). `stratalign spec NAME`
prints a named method's config, and `stratalign evaluate --distance-specs FILE ...` compares each
file's distance under its own name. Given config files, a run compares only them, unless
`--methods` names built-in methods too. The run's `evaluation.json` records the configs it
compared (`config.distance_specs`). An ablation is a folder of configs:

```bash
uv run stratalign spec interaction > ablation/interaction_last_1s.json   # edit it
uv run stratalign evaluate --distance-specs ablation/*.json --matches development
```

Every config has the same four keys, all required, and writes every value out; nothing is
implied by a default, except that a DTW config without `feature_frames` computes its features
from every frame, as every config did before the key existed:

```json
{
  "name": "multi_agent_last_1s",
  "time": {"kind": "dtw", "band_frames": 0, "last_frames": 25},
  "frame_cost": "weighted_rms",
  "groups": [
    {"group": "ball_position", "weight": 1.0, "features": {"ball_x": {"scale": 105.0}, "ball_y": {"scale": 68.0}}},
    {"group": "team_centroids", "weight": 1.0, "features": {"att_centroid_x": {"scale": 105.0}, ...}},
    ...
  ]
}
```

| Key | Value |
|---|---|
| `name` | the method's name, not a built-in one's |
| `time` | `{"kind": "dtw", "band_frames": B, "last_frames": L}`: every frame (`L` null) or the last `L` frames, aligned by DTW within a band of `B` frames (0: frame t against frame t only, without DTW). The features are computed from the whole situation, even when only its last frames are compared; an optional `"feature_frames": F` (at least `L`) computes them from the last `F` frames alone, so that nothing earlier can change them (`{"kind": "dtw", "band_frames": 0, "last_frames": 1, "feature_frames": 1}` is a strict single-frame state, E4's corrected configuration A). Or `{"kind": "end_state", "state_frames": N}`: one state, each feature averaged over the last `N` frames. 25 frames are 1 s |
| `frame_cost` | `"weighted_rms"`: the weighted mean of the groups' RMS differences; or `"euclidean"`: the Euclidean distance over every feature (the weights play no part) |
| `groups` | in column order, each `{"group": name, "weight": w, "features": {...}}`. Group names are those of `features/` (`docs/methods/features.md`), and a group lists every one of its features as `{"scale": s}`, the divisor of its raw value. A weight of 0 keeps a group's columns but leaves it out of the frame cost |

Three things follow from these and are not keys:

- **Undefined features.** Along a DTW path, a group that is undefined in either frame (the carrier
  groups without a carrier, a velocity before its lag) is left out of that pair's frame cost. An end
  state needs a value for every feature, so under `"end_state"` each carrier feature also gives a
  `"fill"`: its value when no one had the ball in the last frames (`{"scale": 5.1, "fill": 7.5}`).
  `"fill"` is required there and rejected under `"dtw"`.
- **Player tracking.** A config whose only group is `ball_position` needs only the ball, and no
  possessing team; any other needs both teams tracked (`DistanceSpec.tracking`). So does
  `ball_position` with the carrier flag, which needs the players to find the carrier.
- **Mirroring, the carrier and the velocity lag.** They are the same for every distance, so a
  config cannot change them: every config is mirror-invariant (D29), takes the carrier as the
  attacker within 2 m of the ball, and computes velocities over 5 frames (0.2 s). They are still
  arguments of the distance classes in code (for example `mirror_invariant=False`, D29's
  comparison without mirroring), and a spec built that way cannot be written as a config.

`interaction`'s carrier flag is written as the `carrier_status` group, whose one feature,
`carrier_assigned`, is 1 with a carrier and 0 without: as a group of weight `w` it adds `w` to a
frame pair's cost when one frame has a carrier and the other does not, which is the flag's
arithmetic, term for term. Written so, every named distance gave the same distances, per-pair
distances and lower bounds as its class (1,067 frozen situations, 2026-12-14), with the flag's
weight at 0 and at 1.

An unknown key, group or feature, a group that does not list exactly its features, or a value of
the wrong type, is an error that names it.

**Configs in this format reproduce master's results.** On the same 23 frozen matches, one
`evaluate` run with 13 configs and no built-in method reproduced, row for row, the scores of the
code before (`26a4bc3`). The 13 were:

- the 5 named methods exported with `stratalign spec` (its defaults run);
- `ball`, `multi_agent` and `interaction` with `"last_frames": 25`, `interaction_no_pressure` with
  5 and `end_state` with `"state_frames": 25` (its `--last-seconds` run);
- `ball`, `multi_agent` and `interaction` with `"band_frames": 0` (its `--band-seconds 0` run).

All 26 comparisons, with and without SoccerTrack, were byte-identical (2026-12-14).

**The state-versus-path grid, rebuilt from configs.** The 12 cells of D47's grid (ball,
multi-agent and interaction × 5 s with DTW, 5 s without, the last 1 s, the last frame) as 12 config
files (`"band_frames"` 10 or 0, `"last_frames"` null, 25 or 1), in one `stratalign evaluate
--matches development --distance-specs grid/*.json` on the prepared corpus (42 development
matches, 4,507 situations; D54's code, 2026-12-15). Every k = 20 row (Brier score, log-loss and
count, with the base rate's) was byte-identical to D48's four master runs
(`outputs/evaluations/2026-12-13_*_grid-*`, 48 of 48), and all 48 cells of the four published
gain tables (`docs/methods/state_versus_path.md`, PR #246) came out equal to five decimals.

**A built-in method and its config give the same results.** Each of `ball`, `multi_agent`,
`interaction`, `interaction_no_pressure` and `end_state` was exported with `stratalign spec`,
renamed `*_config`, and run next to the built-in one in the same `evaluate` (the 23 frozen
matches of the next section). Every score was byte-identical, with and without SoccerTrack.
`evaluate` built from the specs also gave byte-identical results to the code before, in the
three runs below.

## The per-pair reference

`__call__` computes every frame pair's cost with `reference_frame_costs`, then DTW one cell at a
time (`dtw/reference.py`). It adds each term's squared differences column by column, as the
batched kernel does, so the two agree exactly. The tests check that they do: the reference is an
independent implementation of the same distance, not the kernel called once.

## Moving the distances onto the platform changed no result

The refactor (D52) kept every output identical:

- **On frozen situations:** 1,067 Metrica and IDSSE situations, saved to a file because the
  prepared corpus was being rebuilt. The check covered 17 settings across the four distances
  (weights, bands, last frames, caching, mirror invariance, carrier settings, 1, 5 and 25
  end-state frames). `__call__`, `distances_to`, `lower_bounds_to`, frame features, flags,
  mirror columns and `state_trajectory` were byte-for-byte equal to the code before, as was
  every feature function.
- **One internal difference:** `interaction` with a shape group's weight set to 0 used to keep
  that group as a cost term of weight 0, which `multi_agent` dropped. The platform drops it for
  both. A term of weight 0 adds nothing, so the distances and bounds are unchanged, and no
  recorded run sets a shape weight to 0.
- **Full evaluations:** a frozen copy of 23 prepared matches (Metrica 2, IDSSE 7, PFF 4,
  SoccerTrack 10) was used. `stratalign evaluate` gave byte-identical `scores.csv` and
  `comparisons.csv`, pixel-identical `calibration.png` and the same records (timings aside), with
  and without SoccerTrack, in three runs:
  - every method and the classifier;
  - `--last-seconds` set for five methods;
  - `--band-seconds 0` for four.
- **The live search and the benchmark:** `stratalign search` at 15 moments of five matches gave the
  same precedents and forecasts. `stratalign benchmark` (10^4 situations, 40 queries) gave the same
  pruning and exhaustive checks for each of the four distances.
- **Speed:** `multi_agent`, `interaction` and `end_state` compute their features and score
  candidates as fast as before or faster. The ball distance's class cached nothing, so it built every
  candidate's features again on each query, through the platform: 4.6 ms per query against 280
  candidates, against 3.8 ms before. `evaluate` caches the ball distance's features from D53 on,
  and ranks with it in 20.0 s against 19.6 s before.
