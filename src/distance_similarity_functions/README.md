# distance_similarity_functions

Ways to measure how similar two soccer situations are (lower distance = more
similar). Each one implements `DistanceFunction` from `base.py`, so they can be
swapped and compared.

- `base.py`: the `DistanceFunction` interface
- `ball_dtw.py`: `BallDTWDistance`, DTW over ball x/y with a Sakoe–Chiba
  window (default 10 frames). Score = cumulative cost / length, i.e. mean
  metres per frame. Rejects missing ball positions.
