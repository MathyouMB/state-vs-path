#!/usr/bin/env bash
# E3: ball only and ball + team shape, comparing the last 5, 4, 3, 2, 1, 0.2 s and 1 frame of
# each 5 s situation, without DTW (frame t against frame t). E2 is the same with DTW.
# Run from the repository root after preparing the corpus (README.md).
set -euo pipefail

CORPUS=${CORPUS:-outputs/experiments/corpus}
OUT=${OUT:-experiments/e3/results}

for window in 5s:5 4s:4 3s:3 2s:2 1s:1 0.2s:0.2 1frame:0.04; do
  label=${window%%:*}
  seconds=${window#*:}

  uv run stratalign evaluate --corpus "$CORPUS" \
    --methods ball --last-seconds "ball=$seconds" --band-seconds ball=0 \
    --distance-specs "experiments/e3/configs/last_$label/ball_team_shape.json" \
    --classifiers \
    --matches all --situation-seconds 5 \
    --workers 14 \
    --name "e3-last-$label" \
    --output-dir "$OUT/last_$label"
done
