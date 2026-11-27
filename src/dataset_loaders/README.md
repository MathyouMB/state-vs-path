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
