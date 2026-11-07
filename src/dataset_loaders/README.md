# dataset_loaders

Adapters that load raw provider data from `data/raw/` into the
`soccer_situation_domain` types. Provider-specific parsing stays here.

- `metrica.py`: Metrica sample games 1 and 2 (CSV) → `MetricaMatch`
  (per-period `TrackingSequence`, player IDs, frame numbers, raw events)
