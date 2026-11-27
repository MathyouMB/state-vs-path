# segmentation

Turns a loaded match into `Possession`s and 5 s `Situation`s for retrieval.

- `possessions.py`: rule-based Metrica possession segmentation (rules and
  limitations in the module docstring) and situation extraction. Each
  situation is the first 5 s of a possession; what followed is kept
  separately as its continuation.
- `outcomes.py`: outcome labels for each situation, from its possession's
  events and continuation: next action, how the possession ends, and whether
  the ball reaches the final third. Situations whose possession ended inside
  the 5 s window get no labels. Definitions are in the module docstring and in
  `docs/decisions.md` (D6).

Summary stats: `uv run python -B scripts/segment_possessions.py`
