# Mirror invariance

Code: `src/distance_similarity_functions/mirror.py`, and the `mirror_invariant` field of
every distance (`BallDTWDistance`, `MultiAgentDistance`, `InteractionAwareDistance`,
`EndStateDistance`, `OutcomeAwareDistance`, `Play2VecDistance`). Decision:
`docs/decisions.md`, D29.

## What it means

The research program (Project 4, problem statement and P4-a step 2) asks for a distance
that is "role-permutation- and left–right-flip-invariant", with "mirrored/permuted copies
[...] distance-zero" verified by construction. Role permutation was already covered: every
feature is computed from a team's set of positions. Left–right was not: orientation
normalisation (`pitch_orientation`) makes the team in possession attack +x, but a play
down the left wing and the same play down the right were still apart.

A situation's *mirror image* is its reflection across the pitch's long axis, y -> -y
(`soccer_situation_domain.tracking.mirrored`). It keeps the attacking direction, so it
needs no new orientation. A mirror-invariant distance is

    d(a, b) = min( d0(a, b), d0(mirror(a), b) )

where `d0` is the distance without invariance (`mirror_invariant=False`).

## Why it can be done on the features

For the three DTW distances, reflecting a situation negates some per-frame features and
leaves the rest unchanged. Those features are the distance's `mirror_columns`:

| Distance | Negated (`mirror_columns`) | Unchanged |
|---|---|---|
| `ball` | ball y | ball x |
| `multi_agent` | ball y, attacking and defending centroid y | every x, compactness, width, depth, defensive line |
| `interaction` | the same three | the rest of `multi_agent`, and pressure, support, closing speed and carrier status, which are distances and speeds |
| `end_state` | ball y, ball y velocity, attacking and defending centroid y and centroid y velocity | every x and x velocity, speeds, distances, counts, and the goal angle and touchline distance, which use \|y\| |
| `outcome_aware` | the same six `end_state` columns | the rest of `end_state`, and the predicted outcome probabilities: the model reads only the unchanged columns and every column squared |

So the distance negates those columns of the query's features, runs the same kernel for
both versions of the query, and keeps the smaller score. Nothing about the candidates
changes, so a stored index needs only one copy of each situation.

Negating a number is exact in floating point, and every frame cost uses only differences
of features (their squares or norms), so:

- **A mirrored copy is at distance exactly 0:** `d0(mirror(a), mirror(a)) = 0`.
- **It is symmetric**, if `d0` is: `d0(mirror(a), b) = d0(a, mirror(b))`, because negating
  both sides leaves every difference's square unchanged, so mirroring either side or both
  gives the same distance.
- **Mirroring the tracking and negating the features agree exactly.** The centroid of
  negated positions is the negated centroid; width, depth and compactness are unchanged; the
  goalkeepers, found by mean x, are the same players.

## Lower bounds and pruning stay exact

If `L0(q, c) <= d0(q, c)` for both versions of the query, then

    min( L0(a, c), L0(mirror(a), c) ) <= min( d0(a, c), d0(mirror(a), c) ) = d(a, c)

so the smaller of the two bounds is a lower bound on the mirror-invariant distance. Each
distance's `lower_bounds_to` and the feature index's bounds take that minimum. The
cascade and the index prune with it exactly as before, and their results still equal
brute force (tested). The cost is about twice the bounding and scoring of a query; the
stored features, and so the memory, do not change.

Prefix search (P4-c) is unaffected: a prefix of the mirror image is the mirror image of
the prefix, frame by frame.

## play2vec

The play2vec baseline is learned: its play vector of a mirror image is not the
reflection of anything, so the column trick does not apply, and `d0(mirror(a), b)` need
not equal `d0(a, mirror(b))`. Its mirror-invariant distance is therefore the smallest
of the four distances between the vectors of `a`, `mirror(a)`, `b` and `mirror(b)`. That is
symmetric, and zero for a mirrored copy. Each situation's two vectors are cached, and
`precompute_features(..., mirrored=True)` computes the mirror images' segment features
once per evaluation, as for the plain ones.

The model is trained on the situations as they are, not on mirrored copies.

## What is not mirror-invariant

- The gradient-boosting classifier (D26) is not a distance; its features include y
  coordinates as they are.
- The speed benchmark's augmentation (D15) mirrors some variants. Under a mirror-invariant
  distance a mirrored variant is now as close to its source as an unmirrored one with the
  same other transforms.
