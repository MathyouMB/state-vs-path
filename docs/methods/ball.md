# Ball-only distance

Config: `ball` in `src/core/domain/distance_similarity_functions/named_specs.py`
(`stratalign spec ball`). Evaluation method: `ball`, StratAlign 1.0's distance and the baseline.

Two situations are compared by their ball trajectories alone, under DTW.

## Score

    score = C / n

C is the cumulative cost of the best DTW alignment: the sum of the Euclidean distances, in
metres, between aligned ball positions. n is the number of frames. The score is the mean metres
per frame along the alignment: 0 for identical trajectories, and d for a stationary ball
displaced by d metres. For situations of equal length, dividing by n is a constant, so rankings
are the same as ranking by the cumulative cost.

That is why the config divides the ball's x and y by 1 (`"scale": 1.0`) and uses the Euclidean
frame cost: the score stays in metres, and a metre counts the same along the pitch and across
it. The other distances divide by pitch dimensions or corpus spreads because they mix kinds of
quantity (`docs/methods/distance_specs.md`).

## Constraints

- Both situations must have the same number of frames (5 s at 25 Hz is 125 frames).
- The alignment stays within a Sakoe–Chiba band: frame i can only match frames j with
  |i − j| ≤ 10 (0.4 s). A band of 0 is the plain frame-by-frame (lockstep) distance.
- Only the ball's x and y are used; any further column (its height) is ignored.
- A missing ball position (NaN) is rejected, never interpolated. The distance needs no player
  tracking and no possessing team, since it reads only the ball position.
- It is mirror-invariant (D29): the score is the smaller of the DTW against the query and
  against the query reflected left to right (y → −y).
