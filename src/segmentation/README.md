# segmentation

Turns a loaded match into `Possession`s and 5 s `Situation`s for retrieval.

- `possessions.py`: rule-based Metrica possession segmentation (rules and
  limitations in the module docstring) and situation extraction. Each
  situation is the first 5 s of a possession; what followed is kept
  separately as its continuation.

Summary stats: `uv run python -B scripts/segment_possessions.py`
