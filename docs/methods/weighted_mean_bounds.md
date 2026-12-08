# Lower bounds for variable-weight frame costs

Code: `src/core/domain/distance_similarity_functions/dtw/weighted_mean_bounds.py` (`variable_weight_lower_bounds`).

`grouped_cost_lower_bounds` (`lower_bounds`) needs every cost term counted in every
frame pair. The interaction distance's frame cost does not have that shape: an
`"rms_if_defined"` term (pressure, support, closing speed) counts only where both frames
define it, and then adds its weight to the denominator too, and an optional flag term adds
`flag_weight` when the two frames' ball-carrier flags differ. `variable_weight_lower_bounds`
bounds `grouped_cost_dtw` for any such frame cost from below, so the same pruning works.

## The bound

A frame cost is a weighted mean of term values over the terms that are *active* for that
frame pair (see `dtw.banded.CostTerm`):

    cost(i, j) = sum_t w_t v_t(i, j) / sum_t w_t        over active terms t

`"rms"` and `"norm"` terms and the flag term are always active; an `"rms_if_defined"`
term is active where both frames define all its columns. For candidate frame j, DTW only
pairs it with query frames i in the band `|i - j| <= window`. Over those i:

- an always-active term is at least `l_t`: the term evaluated on each column's gap from
  `c[j]` to the query's min/max envelope over the band (as in `lower_bounds`);
- the flag term is at least 1 if every query frame in the band has the other flag, else 0;
- an `"rms_if_defined"` term can be active only if the candidate defines it at j and some
  query frame in the band does. Its value is then at least `l_t` computed on the envelope
  of just those query frames. Otherwise it is never active for this j.

Whatever subset S of the possibly-active optional terms is active, the cost is at least
`(A + sum_{t in S} w_t l_t) / (W + sum_{t in S} w_t)`, where A and W sum the always-active
terms' `w_t l_t` and `w_t`. The smallest value of that over all S is reached by adding
the optional terms in increasing order of `l_t` while each is below the running mean (a
term below the mean pulls it down; one at or above it cannot), so the frame bound is that
minimum. Every warping path visits each candidate frame at least once and frame costs are
non-negative, so `DTW / n >= sum_j frame_bound(j) / n`.

Floating point: the bound is computed in a different order from the cost, so it is scaled
down by `SAFETY_FACTOR` (1 - 1e-9), far more than the rounding of the sums involved.
A candidate with NaN in an always-active column gets -inf (never pruned, as in
`lower_bounds`); NaN in an `"rms_if_defined"` column just means "undefined there".
