# Stage 1 cross-provider dataset comparison

Updated: 2026-10-04. Scope: raw data currently available under `data/raw/`.
The legacy SoccerTrack demo is excluded; “SoccerTrack-v2” below means the
actual non-video v1.2 release.

This report is descriptive only. No raw data was changed, and no coordinates
were normalized, frames resampled, velocities derived, possessions segmented,
or canonical representation designed.

## Evidence notation

- **V** — verified directly from a representative local raw file.
- **D** — directly and unambiguously derived from verified raw values.
- **Doc** — stated by provider documentation but not independently established
  by the bounded inspector.
- **U** — unavailable or genuinely unknown; no value was inferred to fill it.

The inspectors sampled Metrica Game 1, SkillCorner match 1874553, IDSSE match
DFL-MAT-J03WMX, SoccerTrack-v2 match 117092, and PFF match 3813. Counts cover
the whole local directory; detailed field claims refer to those representative
files unless noted.

## Comparison

| Property | Metrica | SkillCorner | IDSSE | SoccerTrack-v2 | PFF World Cup 2022 |
|---|---|---|---|---|---|
| Matches locally available | **V:** 3 samples: two legacy CSV games and one FIFA EPTS game | **V:** 20 tracking matches | **V:** 7 tracking + event + match-information sets | **V:** 10 matches / 20 GSR half files | **V:** 33/64 tracking; metadata 64/64; rosters 64/64; events cover 64/64 |
| Tracking sampling rate | **D:** 25 Hz in sampled legacy game from 0.04 s spacing; Game 3 not verified here | **Doc/V:** 10 Hz; frame/event timing is consistent with 0.1 s frames | **Doc/V:** 25 Hz; timestamps differ by 0.04 s | **V:** 25 Hz in GSR header and raw period metadata | **V:** 29.97 Hz in match metadata; 29.970 Hz from frame spacing |
| Pitch dimensions | **Doc:** 105 × 68 m for legacy sample; Game 3 has EPTS metadata | **V:** 105 × 68 m in sampled match metadata; stored per match | **V:** 105 × 68 m in match information | **V:** 105 × 68 m in raw metadata | **V:** 105 × 68 m in sampled stadium/pitch metadata |
| Coordinate units | **V:** normalized `[0,1]` player, ball, and event coordinates in legacy CSV | **V:** metres | **V:** tracking in metres; events also metric but use a different native range | **V:** metres in GSR pitch boxes and ball NPZ | **Doc/raw-consistent:** metres |
| Coordinate origin | **Doc/V:** top-left of normalized pitch in legacy format | **Doc/V:** pitch centre | **V:** tracking centre; events use a corner-based `0..105` / `0..68` system | **V:** pitch centre | **Doc/raw-consistent:** pitch centre |
| X-axis orientation | **Doc:** legacy x increases left-to-right | **Doc:** length axis; positive direction follows provider field model | **Doc/raw-consistent:** tracking +x toward the right-hand pitch end; event x runs `0→105` | **Doc/V:** +x toward the right half in the fixed main-camera view | **D:** negative/positive x correspond to left/right pitch halves; exact camera/venue naming is not encoded in sampled metadata |
| Y-axis orientation | **Doc:** legacy y increases top-to-bottom | **U:** width axis is documented, but the positive touchline is not named in sampled metadata | **Doc/V:** tracking +y is upward; event y has a different origin/orientation | **U:** fixed camera-relative width axis, but upstream descriptions conflict on whether +y is top-of-view or the nearer touchline | **U:** width-axis sign is present numerically, but its named physical/camera direction was not verified |
| Frame identifier | **V:** integer `Frame` column | **V:** integer `frame` | **V:** `Frame.N` | **V:** one-based six-digit suffix of GSR `image_id`; ball uses the same frame; BAS has explicit `frame` | **V:** integer `frameNum` |
| Game clock / timestamp | **V:** `Time [s]` plus period | **V:** timestamp string plus period; null outside tracked play | **V:** absolute ISO-8601 `Frame.T` | **D/V:** no per-frame clock in GSR; `(frame-1)/25` gives half time. BAS supplies half clock and millisecond `position` | **V:** `videoTimeMs`, `periodElapsedTime`, `periodGameClockTime`, and period |
| Period / half | **V:** `Period` | **V:** `period`; metadata playing-time periods | **V:** `FrameSet.GameSection` | **V:** separate `_1st` / `_2nd` GSR and ball files; BAS `gameTime` carries half | **V:** integer `period`; metadata provides period video boundaries |
| Player identifier | **V:** anonymized `Player<number>` column identity | **V:** `player_id`, joined to metadata `players.id` | **V:** `PersonId`, joined to match information | **V:** persistent `attributes.player_id`; `track_id` is half-local; jersey also present | **V:** tracking has jersey number only; team + jersey joins the per-match roster's player ID |
| Team identifier | **V:** implicit Home/Away file | **V:** player ID joins metadata `team_id`; possession uses home/away group | **V:** `FrameSet.TeamId` | **V:** half-local left/right in GSR/BAS; raw metadata maps player ID to stable provider team ID and home/away | **V:** separate home/away arrays; metadata/roster provide stable team IDs |
| Player x/y | **V:** paired player columns | **V:** `player_data.x/y` | **V:** `Frame.X/Y` | **V:** GSR `bbox_pitch.x_bottom_middle/y_bottom_middle`; processed and raw pitch boxes coexist | **V:** raw and smoothed home/away player x/y |
| Player velocity | **U:** unavailable | **U:** unavailable in tracking JSONL | **V:** scalar speed `S`; direction `D` and acceleration-like `A` channels also exist | **U:** unavailable | **V:** scalar `speed` on raw player observations; no x/y velocity components and no speed on smoothed rows |
| Ball x/y | **V:** final Ball x/y columns | **V:** `ball_data.x/y` | **V:** BALL FrameSet `X/Y` | **V:** auxiliary ball NPZ `x/y`, aligned one row per GSR frame | **V:** raw `balls` and smoothed `ballsSmoothed` x/y |
| Ball z | **U:** unavailable | **V:** `ball_data.z` | **V:** BALL FrameSet `Z` | **U:** unavailable | **V:** raw and smoothed ball `z` |
| Ball velocity | **U:** unavailable | **U:** unavailable | **V:** scalar ball speed `S` plus direction `D` | **U:** unavailable | **U:** unavailable in sampled raw/smoothed ball objects |
| Attacking direction | **U:** not encoded in sampled legacy tracking | **V:** `home_team_side` per period (`left_to_right`, `right_to_left`) | **V:** kickoff events declare `TeamLeft` and `TeamRight`; an attack vector is derivable with period/team context | **V/U:** left/right team sides swap at halftime, but no explicit attack-vector field | **V:** `homeTeamStartLeft` and optional extra-time counterpart; attack direction is derivable by period |
| Visibility information | **U:** no explicit flag | **V:** `is_detected` distinguishes detected from extrapolated; image-corner projection describes visible field region | **U:** no explicit player visibility; ball has `BallStatus` | **U:** no per-object visibility; image rows have labeling flags; auxiliary ball has integer status | **V:** per-player and ball `VISIBLE` / `ESTIMATED` |
| Confidence information | **U:** unavailable | **U:** no confidence value; `is_detected` is a state, not confidence | **U:** no verified confidence field | **U:** no per-object confidence in GSR; ball status meanings are undocumented locally | **V:** categorical player confidence `HIGH` / `MEDIUM` / `LOW` |
| Missing-player representation | **V:** fixed columns containing NaN | **V:** player may be absent; present rows use `is_detected=false` when extrapolated | **V:** missing object/frame is absent from its FrameSet trajectory | **V:** absent object annotation; no explicit missing flag | **V:** off-camera positions can remain as `ESTIMATED`; an absent array entry would be missing. Sampled first 20,000 frames retained 22 player rows |
| Missing-ball representation | **V:** Ball x/y may be NaN | **V:** null x/y outside tracked play; `is_detected=false` for extrapolated ball | **V:** absent ball frame and/or `BallStatus`; exact code semantics not decoded here | **V:** NaN x/y and status `-1` in the sampled first missing row; codes `0..3` exist but meanings are unknown | **V:** raw ball array can be empty; otherwise visibility distinguishes visible/estimated. Sampled first 20,000 frames had 10,661 empty raw-ball arrays |
| Event data | **V:** event CSV with team/type/subtype, actors, positions, and start/end | **V:** dynamic events and phases-of-play CSVs with extensive labels/outcomes | **V:** synchronized Sportec event XML with passes, shots, duels, restarts, outcomes, etc. | **V:** BAS has 12 ball-action classes and actor/team IDs; raw provider event export is also retained | **V:** standalone per-match event JSON plus embedded `game_event` and `possession_event` on tracking frames |
| Event timestamps | **V:** period, start/end frame, start/end seconds | **V:** period, frame start/end, time start/end | **V:** absolute ISO-8601 `EventTime` | **V:** half-local `frame`, millisecond `position`, and `gameTime` | **V:** video seconds, game clock, start/end frame, and period |
| Event/tracking synchronization | **V:** shared frame and seconds fields | **V:** shared frame and time fields | **V:** shared absolute timestamps and match IDs; tracking/event spatial coordinates still differ | **V:** v1.2 explicit BAS frame equals time-derived one-based GSR frame in sample; ball uses same half-local frame | **V:** embedded events carry tracking frames; first standalone event differed from first tracking video time by 0.000380 s |
| Possession information | **U:** no explicit continuous possession field; event team exists | **V:** frame-level `possession.player_id/group`; event and phase possession fields | **V:** ball `BallPossession` code and event `BallPossessionPhase` attributes | **U:** no continuous possession track; BAS supplies actor/team only at actions | **V:** embedded and standalone possession-event records; not a continuous frame-level owner in every row |

## SoccerTrack-v2 artifact roles

The P4-a pitch-space player trajectories should come from **GSR object
annotations**, specifically the bottom-middle of `bbox_pitch`. They cover the
full released halves at 25 Hz and carry player identity, half-local track ID,
role, jersey, and left/right team side.

- **GSR:** primary player trajectory source. The shipped files are large
  SoccerNet-COCO objects, not the older documented flat-record layout. Do not
  `json.load` an entire half.
- **ball:** primary ball x/y companion for P4-a. It is frame-aligned with GSR,
  but it is reconstructed from event anchors and linear interpolation rather
  than independently observed at every frame.
- **BAS:** synchronized action context. It supplies action class, actor, team
  side, half-local frame, and millisecond position.
- **raw/calibration:** provider team/player metadata and provenance for how GSR
  was generated/projected. Useful for validation and identity mapping, not as
  the preferred retrieval trajectory.
- **MOT:** 4-minute image-space player bounding-box benchmark. It has no ball,
  is not full-match pitch-space tracking, and should not enter the P4-a corpus.
- **videos:** intentionally absent and unnecessary for this stage.

## PFF coverage

PFF currently has only **33 usable tracking matches**. The presence of all 64
metadata files, all 64 rosters, and events covering all 64 matches does not
make the other 31 matches tracking examples. P4-a can use the 33-match subset
now; corpus-size reporting must keep tracking coverage separate from companion
coverage.

## Cross-provider incompatibilities

### Spatial representation

- Metrica legacy data is unit-square normalized; all other sampled tracking
  feeds are metric.
- Origins differ: Metrica uses a corner, while SkillCorner, IDSSE tracking,
  SoccerTrack-v2, and PFF use pitch-centred coordinates.
- Axis signs are not uniformly documented. SkillCorner and PFF identify pitch
  axes but do not name the positive physical touchline in the sampled metadata.
  SoccerTrack-v2's upstream descriptions of +y conflict.
- Pitch size is explicit in all sampled datasets, but Metrica's two legacy
  games and its EPTS Game 3 use different file formats.
- IDSSE tracking and event locations are not in the same native coordinate
  system: tracking is centre-origin while event coordinates occupy a
  corner-based 105 × 68 range with a different y convention.
- PFF and SoccerTrack-v2 expose alternative positional products
  (raw/smoothed and processed/raw pitch boxes respectively). A later layer must
  choose or preserve variants explicitly rather than mix them silently.

### Temporal representation

- Native rates are 10 Hz (SkillCorner), 25 Hz (Metrica legacy, IDSSE,
  SoccerTrack-v2), and 29.97 Hz (PFF).
- Metrica and SkillCorner expose match-relative clocks; IDSSE exposes absolute
  timestamps; PFF exposes video time and multiple game clocks; SoccerTrack-v2
  GSR exposes frames and requires half-time derivation.
- Frame numbering differs in base and scope. SoccerTrack-v2 frames are
  one-based and half-local; IDSSE example frames start at 10000; provider
  continuation frames in PFF may omit `gameRefId`.
- Period naming differs (`Period`, numeric period, `GameSection`, separate
  half files). Extra-time/source periods are not uniformly released.
- Cross-provider comparisons therefore cannot use raw frame numbers as time.
  No resampling decision is made in this report.

### Identity

- SkillCorner, IDSSE, and SoccerTrack-v2 have provider player IDs that join to
  metadata. SoccerTrack-v2 also has half-local `track_id` values.
- Metrica uses anonymized player-column identities.
- PFF tracking uses jersey numbers; stable player IDs require a team-aware
  roster join. Jersey alone is not a safe corpus-wide identity.
- Team encoding ranges from separate files/arrays, through provider team IDs,
  to SoccerTrack-v2 left/right labels that swap at halftime.
- P4-a will eventually need anonymous or role/permutation-invariant comparison,
  but this report does not choose an identity abstraction or matching method.

### Missingness and observation quality

- Metrica retains fixed columns and writes NaN.
- SkillCorner distinguishes detected from extrapolated positions and may omit
  off-camera players entirely; camera-coverage polygons are available.
- IDSSE represents trajectories per object; a missing observation is an absent
  frame, with no verified player-visibility flag.
- SoccerTrack-v2 omits a GSR object row and provides no per-player confidence.
- PFF explicitly distinguishes `VISIBLE` and `ESTIMATED` and provides
  categorical confidence; estimated players often keep 22-player state even
  outside direct broadcast coverage.
- These states are semantically different. Treating all of them as generic
  nulls—or treating estimates as observations—would discard important quality
  information.

### Ball representation

- All five usable sources provide ball x/y, but SoccerTrack-v2's ball is an
  event-anchored reconstruction rather than an independently observed track.
- SkillCorner, IDSSE, and PFF provide ball z; Metrica and SoccerTrack-v2 do not.
- PFF supplies raw and smoothed ball positions. SkillCorner marks detection vs
  extrapolation. IDSSE supplies `BallStatus` and possession codes.
- Missingness is encoded as NaN, null, absent FrameSet/frame, an empty array,
  or provider-specific status depending on source.
- Only IDSSE supplies a verified provider ball speed.

### Velocity

- IDSSE supplies scalar speed for players and ball, plus direction and an
  acceleration-like channel.
- PFF supplies scalar speed only on raw player observations.
- Metrica, SkillCorner, and SoccerTrack-v2 do not provide player velocity in
  the selected tracking representation.
- Comparable vector velocities would therefore need a later derived method;
  none are calculated here.

### Events

- Every provider has some event data, but schemas range from simple Metrica
  CSV rows to deeply nested IDSSE/PFF records and SkillCorner dynamic events.
- Synchronization is strong but heterogeneous: shared frame/time, absolute
  timestamp, half-local frame/milliseconds, or embedded frame events.
- IDSSE event coordinates need a spatial transform separate from tracking.
- Outcome/detail richness differs substantially. SkillCorner, IDSSE, and PFF
  expose rich outcomes; SoccerTrack-v2 BAS is a focused 12-class action set.
- Explicit possession is present in SkillCorner, IDSSE, and PFF, but absent as
  a continuous field in Metrica and SoccerTrack-v2. No possession segmentation
  is attempted here.

## Minimum common information

The following appears feasible across every usable provider, with the stated
qualification:

| Information | Common? | Evidence / qualification |
|---|---|---|
| Match | Yes | Direct ID except Metrica legacy, where it is unambiguously supplied by directory/file name |
| Period / half | Yes | Direct field or separate SoccerTrack-v2 half file |
| Time within period | Yes | Direct for four providers; clearly derived from SoccerTrack-v2 frame and declared 25 Hz |
| Team | Yes | Direct Home/Away/team ID, or SoccerTrack-v2 side mapped to raw team metadata |
| Within-match player/track identifier | Yes, qualified | Direct provider/anonymized ID for four; PFF requires team + jersey roster join |
| Player x/y | Yes | Directly available for all, but coordinate transforms differ |
| Ball x/y | Yes, qualified | Direct for four; SoccerTrack-v2 is reconstructed and must retain that provenance |
| Pitch dimensions | Yes | Present in local metadata or provider documentation for every sampled source |
| Event timing | Yes | All providers have synchronized event timing, but event vocabularies are not common |

This does **not** mean all fields are equally observed or equally reliable.
The minimum must retain missingness and provenance; otherwise the apparent
commonality of x/y would be misleading.

## Optional/provider-specific information

- ball z: SkillCorner, IDSSE, PFF;
- provider player speed: IDSSE and PFF raw observations;
- provider ball speed: IDSSE;
- explicit visibility: SkillCorner detection state and PFF visibility;
- categorical confidence: PFF;
- camera-visible pitch polygon: SkillCorner;
- raw/smoothed position alternatives: PFF;
- processed/raw pitch alternatives: SoccerTrack-v2;
- explicit attacking side: SkillCorner; side/start-position metadata in IDSSE,
  SoccerTrack-v2, and PFF;
- continuous/provider possession information: SkillCorner, IDSSE, and PFF;
- absolute timestamps: IDSSE;
- ball-action height and detailed outcomes: provider-specific event feeds;
- stable provider player identity: strongest in SkillCorner, IDSSE, and
  SoccerTrack-v2; roster-derived in PFF; anonymized in Metrica.

## Blockers / unknowns before canonical schema design

| Dataset | Unknown/problem | Resolvable from existing local data? | Investigation needed |
|---|---|---|---|
| Metrica | Game 3 uses EPTS/XML+JSON rather than the legacy schema sampled by the inspector; its exact clock, identity, and coordinate mapping have not been compared field-by-field | Yes | Extend the bounded inspection to Game 3 using its local metadata or Kloppy, then document whether one Metrica adapter can cover both formats |
| SkillCorner | Positive y-axis touchline is not named in the sampled metadata | Probably | Check the bundled normalization tutorial/field diagram against known event/player positions; record the exact sign convention |
| IDSSE | Exact event-to-tracking spatial transform must preserve the event feed's different origin and y convention | Yes | Validate several synchronized event/player/ball locations or inspect Kloppy's Sportec coordinate transformer |
| SoccerTrack-v2 | Upstream descriptions of +y conflict; ball status codes `-1..3` have no meaning in the local release documentation | Partly | Validate GSR orientation against raw pitch keypoints/calibration; locate generator code or obtain maintainer clarification for ball-status semantics |
| PFF | Positive y direction is not named in sampled metadata; raw vs smoothed positions differ materially | Yes for orientation evidence; representation preference requires analysis | Read the local tracking specification and validate field landmarks/start formations; quantify raw-vs-smoothed differences before selecting a primary variant |
| PFF | Tracking identity is jersey-based while roster identity is player-based; join uniqueness has not been audited across all 33 tracking matches | Yes | Check team + jersey + period against every roster, including substitutions and any reused numbers |

The missing 31 PFF tracking archives reduce corpus coverage but do not by
themselves prevent an informed schema decision for the 33 available matches.

## Reproduction

Run all bounded inspectors and the live summary with:

```bash
python3 -B scripts/inspect_datasets.py
```

Run the actual SoccerTrack-v2 inspector—not the legacy demo—with:

```bash
python3 -B scripts/inspect_datasets.py soccertrack_v2
```

Primary provider references:

- [Metrica sample data](https://github.com/metrica-sports/sample-data)
- [SkillCorner open data](https://github.com/SkillCorner/opendata)
- [IDSSE mirror/documentation](https://huggingface.co/datasets/pysport/idsse-data)
- [SoccerTrack-v2 dataset card](https://huggingface.co/datasets/atomscott/soccertrack-v2)
- [SoccerTrack-v2 shipped GSR format](https://github.com/AtomScott/SoccerTrack-v2/blob/main/docs/format-gsr.md)
- [PFF World Cup release description](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data)
