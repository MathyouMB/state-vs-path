# dataset_loaders

Adapters that load raw provider data from `data/raw/` into the
`soccer_situation_domain` types. Provider-specific parsing stays here; nothing
above this package imports a provider format or kloppy (see `docs/decisions.md`, D2).

Every loader returns a `soccer_situation_domain.match.Match`: per-period
`TrackingSequence` at 25 Hz in centre-origin metres, frame numbers, and
`MatchEvent`s whose `type` is one of the nine shared `EventType` classes. Each
loader translates its provider's events into that vocabulary. Events keep only
what the pipeline uses: team, type, period and start/end frame.

`sources/` holds one parser per dataset, the registry of the four, and their cache:

- `metrica.py`: Metrica sample games 1 and 2 (CSV) → `Match`.
  - Metrica's nine event types are the shared `EventType` vocabulary, so events
    map one to one; an unknown type is a load error.
  - Tracking is parsed by kloppy (`kloppy.metrica.load_tracking_csv`). kloppy
    cannot read the CSV event files, so events use our own parser.
  - kloppy's CSV reader mirrors the y-axis (it stores `1 - y`); the adapter
    undoes it, so positions follow Metrica's documented orientation.
  - A quick pass over the raw files adds the checks kloppy lacks: team labels,
    equal frame counts, and x/y missing together.
  - Loaded matches are cached in memory per process; their arrays are read-only.
- `idsse.py`: IDSSE's 7 matches (DFL/Sportec XML) → `Match`.
  `load_match(idsse_dir, "DFL-MAT-J03WMX")`; `list_matches(idsse_dir)` gives the IDs.
  - Tracking and events are parsed by kloppy (`kloppy.sportec`). Positions equal
    the raw XML exactly; about 20 s per match.
  - Events are translated into the shared `EventType` vocabulary (SET PIECE, PASS,
    BALL LOST, ...) and aligned to tracking frames by absolute time.
  - IDSSE's raw events are loosely annotated (`docs/decisions.md`, D2); their
    times are good enough for segmentation.
- `pff.py`: PFF FC World Cup 2022 (all 64 matches, `docs/decisions.md` D36) →
  `Match`. `load_match(pff_dir, "10517")`; `list_matches(pff_dir)` gives the IDs.
  - Players: PFF's Kalman-smoothed positions, read by kloppy. Ball: PFF's raw
    track, read here, because the smoothed ball is built from the event data
    (`docs/decisions.md`, D7). Estimated (off-camera) positions are used as-is (D4).
  - Resampled from 29.97 Hz to 25 Hz by linear interpolation on PFF's video
    clock (D5). Extra time (periods 3-4) is kept; a shoot-out is dropped.
  - Events are parsed here (kloppy has no PFF event reader), translated into
    the shared `EventType` vocabulary, and placed at `round(startTime * 25)`.
  - About 35-60 s per match.
- `soccertrack.py`: SoccerTrack v2's 10 matches → `Match`.
  `load_match(root, "117092")`; `list_matches(root)`.
  - Our own parser (kloppy cannot read it). Players come from the ~2.7 GB-per-half
    GSR JSON via a byte-level scan (about 25-30 s per match); the parse is
    checked to account for every object annotation.
  - The ball file is used as delivered although it is interpolated between
    event anchors (`docs/decisions.md`, D8).
  - y is negated: SoccerTrack's y points toward the main camera, the mirror
    image of the other datasets.
  - Events (12 ball-action classes, no pass outcomes or fouls) are translated
    into the shared `EventType` vocabulary; a carry, tackle or block by the other
    team is a RECOVERY, and turnovers are otherwise seen as the other team's next
    action.
- `grf.py`: Google Research Football, Radke and Tilbury's 3,000 simulated games (D33)
  → `Match`. `load_match(grf_dir, "grf-0042")`; `list_matches(grf_dir)`. Synthetic play:
  never in the corpus (D15, D34).
  - One period of 3,001 GRF steps at 10 Hz (five minutes), resampled to 25 Hz by
    linear interpolation. Team 0 is home and defends -x all game.
  - GRF's pitch (x -1 to 1, y -0.42 to 0.42, y down) is not to scale; x and y are
    stretched separately onto 105 x 68 m and y is negated.
  - GRF has no events. `derive_events` builds them from the ball owner, the score and
    the ball leaving the pitch: PASS, BALL LOST + RECOVERY, BALL OUT, SHOT (goals only;
    missed and saved shots are not recognised) and SET PIECE for each restart.
  - A file holds three games; the last file read is kept in memory.
- `registry.py`: `DATASETS`, the four corpus datasets by name, and `SYNTHETIC_DATASETS`
  (`grf`), prepared apart from them. Each knows its folder under `data/raw` and has
  `list_matches(raw_root)` and `load_match(raw_root, match_id)`, so every dataset is
  loaded the same way.
- `match_cache.py`: the shared in-memory match cache, keyed on each source file's
  path, size and modification time.

`prepared.py`: the prepared corpus, which is what everything above this package reads.
`write_match` and `read_match` save and load a
  `Match` as `<corpus>/<dataset>/<match_id>/match.json` (readable metadata and
  events) plus `tracking.npz` (the arrays, exactly as loaded). `prepare_corpus`
  writes every match of the chosen datasets (with `synthetic=True`, of
  `SYNTHETIC_DATASETS`), skipping ones already prepared, and
  `list_prepared` finds them again. `stratalign prepare` runs it.

To see a loader's matches end to end, prepare them and draw a moment with
`stratalign figure --match <match> --at MM:SS` (see `src/cli/README.md`).
