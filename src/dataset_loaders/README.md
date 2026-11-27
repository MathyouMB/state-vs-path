# dataset_loaders

Adapters that load raw provider data from `data/raw/` into the
`soccer_situation_domain` types. Provider-specific parsing stays here; nothing
above this package imports a provider format or kloppy (see `docs/decisions.md`, D2).

- `metrica.py`: Metrica sample games 1 and 2 (CSV) → `MetricaMatch`
  (per-period `TrackingSequence`, player IDs, frame numbers, raw events)
  - Tracking is parsed by kloppy (`kloppy.metrica.load_tracking_csv`). kloppy
    cannot read the CSV event files, so events use our own parser.
  - kloppy's CSV reader mirrors the y-axis (it stores `1 - y`); the adapter
    undoes it, so positions follow Metrica's documented orientation.
  - A quick pass over the raw files adds the checks kloppy lacks: team labels,
    equal frame counts, and x/y missing together.
  - Loaded matches are cached in memory per process; their arrays are read-only.
- `idsse.py`: IDSSE's 7 matches (DFL/Sportec XML) → the same `MetricaMatch` and
  `MetricaEvent` types, until the loaders share common domain types.
  `load_match(idsse_dir, "DFL-MAT-J03WMX")`; `list_matches(idsse_dir)` gives the IDs.
  - Tracking and events are parsed by kloppy (`kloppy.sportec`). Positions equal
    the raw XML exactly; about 20 s per match.
  - Events are translated into Metrica's vocabulary (SET PIECE, PASS, BALL LOST,
    ...) so segmentation runs unchanged, and aligned to tracking frames by absolute
    time.
  - IDSSE's raw events are loosely annotated: a pass starts a median of 5-6 m
    from the tracked ball, against 0.35 m for Metrica. Times are good enough for
    segmentation; positions are not exact.
- `_cache.py`: the shared in-memory match cache, keyed on each source file's
  path, size and modification time.

End-to-end IDSSE demo: `uv run python -B scripts/demo_retrievals/compare_idsse.py`.
