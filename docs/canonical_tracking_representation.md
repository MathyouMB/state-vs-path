# P4-a canonical tracking representation — design only

Status: proposed after Stage 1 dataset inspection. This document defines the
target data model and adapter responsibilities. It does not implement
conversion, segmentation, similarity, or retrieval.

## Decision

Represent the corpus as six related logical tables:

1. `matches` — provider identity, pitch geometry, teams, and source provenance.
2. `periods` — period boundaries, native sampling, team direction, and the
   coordinate transform used for that period.
3. `entities` — stable match-scoped players, goalkeepers, referees, and ball.
4. `frames` — native observations on an explicit time axis.
5. `observations` — one entity position per frame and representation variant.
6. `events` — optional provider events synchronized to periods, frames, and
   timestamps.

This relational model is the canonical logical representation. A later
implementation may store it in Arrow/Parquet, a database, or arrays without
changing its semantics.

Do not represent a frame as a fixed player-ordered vector at ingestion time.
Players enter, leave, disappear from view, and have inconsistent identifiers.
Observations are an unordered set keyed by entity identity. A later model can
construct ordered tensors and masks for a particular experiment.

## Coordinate convention

Canonical pitch coordinates are metric:

- origin: pitch centre;
- `x_m`: pitch length axis;
- `y_m`: pitch width axis;
- `z_m`: height above the pitch, when supplied;
- nominal bounds: `[-pitch_length_m/2, +pitch_length_m/2]` and
  `[-pitch_width_m/2, +pitch_width_m/2]`;
- positions outside the pitch remain valid and must not be clipped.

The preferred match-fixed orientation is:

- `+x` is the home team's first-period attacking direction;
- looking in `+x`, `+y` points to the attacking team's left;
- changing an upstream `x` direction therefore normally requires a 180-degree
  rotation (`x'=-x`, `y'=-y`), not an x-only reflection.

Every adapter records its affine transform, original coordinate description,
and an `orientation_quality` value (`declared`, `inferred`, or `unknown`). If a
provider does not declare direction and it cannot be validated safely, retain
the metric transform but mark orientation unknown. Do not silently guess.

Attack-relative coordinates are a derived view, not stored replacements. A
later segment builder may rotate a frame so the focal team attacks `+x`, while
the canonical match coordinates remain recoverable.

## Time convention

Keep every provider's native frames. Do not resample during ingestion.

### `frames`

| Field | Type | Meaning |
|---|---|---|
| `frame_uid` | string | Globally unique canonical frame key |
| `match_uid` | string | `<dataset>:<provider_match_id>` |
| `period_id` | string | Canonical period (`1`, `2`, `ET1`, `ET2`, etc.) |
| `source_frame` | string/int | Unmodified provider frame identifier |
| `frame_index` | int | Zero-based contiguous index within the canonical period |
| `t_period_s` | float | Seconds since the start of the period |
| `t_match_s` | float/null | Continuous match clock when reliable |
| `source_timestamp` | string/null | Original absolute/video timestamp |
| `nominal_rate_hz` | float/null | Declared or validated sampling rate |
| `clock_quality` | enum | `declared`, `derived`, `aligned`, or `unknown` |

Use timestamps, not frame-number arithmetic, at cross-provider boundaries.
Frame numbers remain provenance. Any later temporal resampling must produce a
new derived artifact and record its interpolation policy.

## Identity model

### `matches`

Minimum fields:

- `match_uid`, `dataset`, `provider_match_id`;
- `pitch_length_m`, `pitch_width_m`;
- home and away provider team IDs/names when available;
- source release/version and file manifest;
- data license reference;
- adapter version and inspection warnings.

### `periods`

Minimum fields:

- `match_uid`, `period_id`, `source_period`;
- start/end source frame and clock;
- native nominal rate;
- home and away attacking directions (`+x`, `-x`, or unknown);
- source-to-canonical coordinate transform and orientation quality.

### `entities`

| Field | Meaning |
|---|---|
| `entity_uid` | Stable canonical key scoped to dataset and match |
| `provider_entity_id` | Provider player/object ID, treated as opaque |
| `entity_type` | `player`, `goalkeeper`, `referee`, `ball`, or `other` |
| `team_uid` | Stable match team key; null for ball/referee/unknown |
| `home_away` | `home`, `away`, or `unknown` |
| `jersey_number` | Optional and never used alone as a cross-period identity |
| `role_raw` | Provider role/position text |
| `identity_quality` | `stable`, `period_local`, `jersey_join`, or `unknown` |

Provider player IDs take precedence. A period-local track ID is stored as
observation provenance, not promoted to a match-stable player ID. When only a
jersey number exists, identity is scoped to team and period unless a roster
join proves a broader identity.

## Observation model

Each row describes one entity in one frame for one representation variant.

| Field | Type | Meaning |
|---|---|---|
| `frame_uid` | string | Frame foreign key |
| `entity_uid` | string | Entity foreign key |
| `x_m`, `y_m`, `z_m` | float/null | Canonical metric position |
| `vx_mps`, `vy_mps`, `vz_mps` | float/null | Provider velocity only; null if absent |
| `speed_mps` | float/null | Provider scalar speed, if supplied |
| `observation_status` | enum | Missingness/provenance state below |
| `confidence` | float/null | Provider numeric confidence when available |
| `confidence_raw` | string/null | Provider categorical confidence |
| `representation` | enum | `provider_primary`, `raw`, `smoothed`, etc. |
| `is_primary` | bool | Exactly one preferred variant per frame/entity |
| `source_track_id` | string/null | Provider frame/period-local track ID |
| `source_locator` | string | Source file plus record/frame locator |

Allowed `observation_status` values:

- `observed` — directly present/detected according to the provider;
- `provider_smoothed` — provider-generated smoothed position;
- `provider_extrapolated` — explicit provider extrapolation;
- `estimated` — provider marks the object estimated;
- `event_reconstructed` — reconstructed from event anchors, as with the
  SoccerTrack-v2 auxiliary ball;
- `out_of_view` — explicitly known outside camera coverage;
- `missing` — expected entity has no usable position;
- `unknown` — position exists but its observation provenance is unspecified.

Absence and zero are never interchangeable. Preserve NaN/null as missing and
store the reason separately. Do not synthesize velocity during ingestion;
finite-difference velocity is a later, versioned derived feature.

Where providers supply raw and smoothed coordinates, preserve both variants
and nominate one primary variant in the dataset adapter. The initial default
is the provider's final/smoothed product for positional retrieval, while the
raw variant remains available for sensitivity analysis. This choice must be
validated per dataset before conversion is implemented.

## Ball representation

The ball is an entity with at most one primary observation per frame. It uses
the same coordinate and missingness fields as players. `z_m` is optional.

Ball provenance is especially important:

- observed/detected ball positions must remain distinguishable from estimates;
- extrapolated or smoothed provider values retain that status;
- SoccerTrack-v2 ball positions are `event_reconstructed`, not observations;
- a missing ball remains a row with null coordinates when the provider makes
  the expected frame explicit, otherwise it may be represented by absence plus
  an expected-entity mask in a later tensor view.

## Event representation

Events remain optional context and are not used to define possessions in this
stage.

Minimum fields:

- `event_uid`, `match_uid`, `period_id`;
- `event_type_raw` and optional future `event_type_canonical`;
- `start_t_period_s`, `end_t_period_s`;
- `source_start_frame`, `source_end_frame`;
- actor `entity_uid` and `team_uid` when resolvable;
- event position in canonical coordinates when supplied;
- `sync_method` (`shared_frame`, `shared_timestamp`, `provider_alignment`, or
  `derived`) and `sync_error_s` when measurable;
- original source locator and untouched provider payload reference.

Do not force provider event taxonomies into one vocabulary yet. First retain
lossless timing and identity links; a later event ontology can be layered on
without changing tracking observations.

## Dataset adapter decisions

| Dataset | Primary player positions | Identity/team | Ball | Time and important caveat |
|---|---|---|---|---|
| Metrica | Legacy tracking x/y scaled from `[0,1]` to pitch metres | Player columns; team from Home/Away files | Ball pair in tracking | 25 Hz; direction is not explicit and must be validated |
| SkillCorner | `player_data` metric x/y | `player_id` joined to match metadata | `ball_data` | 10 Hz; retain `is_detected` vs extrapolated and broadcast visibility |
| IDSSE | Observed Sportec position feed | `PersonId`/`TeamId` joined to match information | BALL FrameSet | 25 Hz; tracking and events have different native coordinate conventions |
| SoccerTrack-v2 | GSR `bbox_pitch` bottom-middle; preserve `bbox_pitch_raw` as alternate | persistent `attributes.player_id`; half-local `track_id`; side mapped through raw metadata | auxiliary NPZ as `event_reconstructed` | 25 Hz; GSR/BAS/ball share one-based half-local frames in v1.2 |
| PFF | Provider smoothed player positions as proposed primary; preserve raw positions/speed | team arrays + jersey joined to roster | smoothed and raw ball variants | 29.97 Hz; many continuation frames omit `gameRefId`; only 33 tracking matches local |

Legacy SoccerTrack MOT/demo data is excluded from the P4-a corpus. The
SoccerTrack-v2 MOT subset is also excluded from pitch-state retrieval because
it is a short image-space bounding-box benchmark rather than full-match metric
tracking.

## SoccerTrack-v2 source roles

- `gsr/`: primary full-match player state. Use object annotations only;
  `bbox_pitch` bottom-middle is the processed pitch position.
- `ball/`: frame-aligned auxiliary ball state. Join to GSR by match, half, and
  one-based frame; label every usable position `event_reconstructed`.
- `bas/`: event context. Join using explicit half and frame; retain position-ms
  as a synchronization cross-check.
- `raw/`: provenance, stable team/player metadata, and calibration inputs.
  These files explain how GSR was produced but are not the retrieval state.
- `mot/`: short pixel-space benchmark clips. Exclude from the canonical P4-a
  pitch-state corpus.
- `videos/`: intentionally absent and unnecessary for P4-a.

## Required adapter validation

Before any converted corpus is accepted, an adapter must verify:

1. source files remain unchanged and checksums are recorded;
2. each canonical frame key is unique and time is monotonic within a period;
3. coordinate transforms map pitch landmarks/bounds as documented;
4. team identity is stable across periods even when provider side labels flip;
5. player IDs do not silently collapse distinct players;
6. exactly one primary observation variant exists per frame/entity;
7. missing, estimated, extrapolated, and reconstructed values remain distinct;
8. event/frame synchronization is checked on several known events;
9. ball and player frame ranges are compared and discrepancies reported;
10. round-trip provenance can locate every canonical value in its raw source.

## Explicitly deferred

- physical conversion code and storage format;
- possession segmentation;
- temporal resampling/window length;
- player matching or permutation strategy for similarity;
- feature scaling and velocity derivation;
- distance functions;
- indexing and k-nearest-neighbour retrieval.

Those decisions should be made only after this representation and its dataset
mapping rules are reviewed.
