"""Lower bounds for frame costs whose terms switch on and off: the interaction distance.

``grouped_cost_lower_bounds`` (``lower_bounds``) needs every cost term counted in every
frame pair. The interaction distance's frame cost does not have that shape: an
``"rms_if_defined"`` term (pressure, support, closing speed) counts only where both frames
define it, and then adds its weight to the denominator too, and an optional flag term adds
``flag_weight`` when the two frames' ball-carrier flags differ. ``variable_weight_lower_bounds``
bounds ``grouped_cost_dtw`` for any such frame cost from below, so the same pruning works.

The bound
---------
A frame cost is a weighted mean of term values over the terms that are *active* for that
frame pair (see ``banded_dtw.CostTerm``)::

    cost(i, j) = sum_t w_t v_t(i, j) / sum_t w_t        over active terms t

``"rms"`` and ``"norm"`` terms and the flag term are always active; an ``"rms_if_defined"``
term is active where both frames define all its columns. For candidate frame j, DTW only
pairs it with query frames i in the band ``|i - j| <= window``. Over those i:

- an always-active term is at least ``l_t``: the term evaluated on each column's gap from
  ``c[j]`` to the query's min/max envelope over the band (as in ``lower_bounds``);
- the flag term is at least 1 if every query frame in the band has the other flag, else 0;
- an ``"rms_if_defined"`` term can be active only if the candidate defines it at j and some
  query frame in the band does. Its value is then at least ``l_t`` computed on the envelope
  of just those query frames. Otherwise it is never active for this j.

Whatever subset S of the possibly-active optional terms is active, the cost is at least
``(A + sum_{t in S} w_t l_t) / (W + sum_{t in S} w_t)``, where A and W sum the always-active
terms' ``w_t l_t`` and ``w_t``. The smallest value of that over all S is reached by adding
the optional terms in increasing order of ``l_t`` while each is below the running mean (a
term below the mean pulls it down; one at or above it cannot), so the frame bound is that
minimum. Every warping path visits each candidate frame at least once and frame costs are
non-negative, so ``DTW / n >= sum_j frame_bound(j) / n``.

Floating point: the bound is computed in a different order from the cost, so it is scaled
down by ``SAFETY_FACTOR`` (1 - 1e-9), far more than the rounding of the sums involved.
A candidate with NaN in an always-active column gets -inf (never pruned, as in
``lower_bounds``); NaN in an ``"rms_if_defined"`` column just means "undefined there".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numba
import numpy as np
from numpy.typing import NDArray

from .banded_dtw import CostTerm, band_cells
from .lower_bounds import SAFETY_FACTOR, check_threads, grouped_cost_lower_bounds

_KINDS = {"rms": 0, "norm": 1, "rms_if_defined": 2}
_CHUNKS_PER_THREAD = 4  # ranges per thread, so a slow thread does not hold up the rest


@dataclass(frozen=True)
class VariableWeightEnvelope:
    """What the bound needs from the query, per frame j over the band ``|i - j| <= window``.

    ``lower``/``upper`` (n, F): each column's min/max over the band. For a column of an
    ``"rms_if_defined"`` term, only over the query frames that define that term (all its
    columns finite); ``defined`` (n, G) says, per term, whether any such frame exists.
    ``any_true``/``any_false`` (n,): whether some query frame in the band has that flag.
    """

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    defined: NDArray[np.bool_]
    any_true: NDArray[np.bool_]
    any_false: NDArray[np.bool_]


def variable_weight_envelope(
    query: NDArray[np.float64],
    terms: Sequence[CostTerm],
    window: int,
    query_flags: NDArray[np.bool_] | None = None,
) -> VariableWeightEnvelope:
    if query.ndim != 2 or len(query) == 0:
        raise ValueError(f"expected query (n, F) with n >= 1, got {query.shape}")
    n, features = query.shape
    band_cells(n, window)  # validates window
    flags = np.zeros(n, dtype=np.bool_) if query_flags is None else np.asarray(query_flags, bool)
    if flags.shape != (n,):
        raise ValueError(f"expected query flags ({n},), got {flags.shape}")
    lower = np.full((n, features), np.nan)
    upper = np.full((n, features), np.nan)
    defined = np.zeros((n, len(terms)), dtype=np.bool_)
    any_true = np.zeros(n, dtype=np.bool_)
    any_false = np.zeros(n, dtype=np.bool_)
    for j in range(n):
        band = slice(max(0, j - window), min(n, j + window + 1))
        frames = query[band]
        any_true[j] = flags[band].any()
        any_false[j] = (~flags[band]).any()
        for g, term in enumerate(terms):
            columns = list(term.columns)
            values = frames[:, columns]
            if term.kind == "rms_if_defined":
                values = values[np.isfinite(values).all(axis=1)]
                if len(values) == 0:
                    continue
            defined[j, g] = True
            lower[j, columns] = values.min(axis=0)
            upper[j, columns] = values.max(axis=0)
    return VariableWeightEnvelope(lower, upper, defined, any_true, any_false)


def variable_weight_lower_bounds(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    terms: Sequence[CostTerm],
    window: int,
    query_flags: NDArray[np.bool_] | None = None,
    candidate_flags: NDArray[np.bool_] | None = None,
    flag_weight: float = 0.0,
    envelope: VariableWeightEnvelope | None = None,
    threads: int = 1,
    rows: NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
    """(B,) lower bounds on ``grouped_cost_dtw`` called with the same arguments.

    Shapes as for ``grouped_cost_dtw``: ``query`` (n, F), ``candidates`` (n, F, B), flags
    (n,) and (n, B). ``envelope`` is ``variable_weight_envelope(query, terms, window,
    query_flags)``, if already computed (it depends only on the query).

    ``threads > 1`` bounds contiguous ranges of candidates on that many threads, each by
    the same code, so the result is identical (as in ``lower_bounds``).

    ``rows``, if given, are the candidates (indices into the last axis) to bound; the
    result then has one bound per row, in that order, each equal to its full-run value.
    """

    check_threads(threads)

    if query.ndim != 2 or candidates.ndim != 3 or candidates.shape[:2] != query.shape:
        raise ValueError(
            f"expected query (n, F) and candidates (n, F, B), got {query.shape} and "
            f"{candidates.shape}"
        )
    if not terms:
        raise ValueError("need at least one cost term")
    n, features = query.shape
    batch = candidates.shape[2]
    columns = [c for term in terms for c in term.columns]
    if min(columns) < 0 or max(columns) >= features:
        raise ValueError(f"cost term columns must lie in [0, {features}), got {columns}")
    has_flags = query_flags is not None
    if has_flags != (candidate_flags is not None):
        raise ValueError("give both query_flags and candidate_flags, or neither")
    cf = (
        np.zeros((n, batch), dtype=np.bool_)
        if candidate_flags is None
        else np.asarray(candidate_flags, dtype=np.bool_)
    )
    if cf.shape != (n, batch):
        raise ValueError(f"expected candidate flags ({n}, {batch}), got {cf.shape}")
    if envelope is None:
        envelope = variable_weight_envelope(
            np.asarray(query, np.float64), terms, window, query_flags
        )
    if envelope.lower.shape != query.shape or envelope.defined.shape != (n, len(terms)):
        raise ValueError("envelope does not match the query and terms")
    arguments = (
        envelope.lower,
        envelope.upper,
        envelope.defined,
        envelope.any_true,
        envelope.any_false,
        np.ascontiguousarray(candidates, dtype=np.float64),
        np.ascontiguousarray(cf),
        np.array(columns, dtype=np.int64),
        np.cumsum([0] + [len(term.columns) for term in terms], dtype=np.int64),
        np.array([float(term.weight) for term in terms], dtype=np.float64),
        np.array([_KINDS[term.kind] for term in terms], dtype=np.int64),
        float(flag_weight),
        has_flags,
    )
    which = np.arange(batch, dtype=np.int64) if rows is None else np.asarray(rows, np.int64)
    if which.ndim != 1 or (len(which) and (which.min() < 0 or which.max() >= batch)):
        raise ValueError(f"rows must be candidate indices in [0, {batch})")
    if threads == 1:
        bounds = _kernel(*arguments, which)
    else:
        numba.set_num_threads(threads)
        bounds = _parallel_kernel(*arguments, which, threads * _CHUNKS_PER_THREAD)
    result: NDArray[np.float64] = bounds * SAFETY_FACTOR
    return result


def always_active_lower_bounds(
    query: NDArray[np.float64],
    candidates: NDArray[np.float64],
    terms: Sequence[CostTerm],
    window: int,
    flag_weight: float = 0.0,
    has_flags: bool = False,
    threads: int = 1,
) -> NDArray[np.float64]:
    """(B,) cheap lower bounds on the same distance as ``variable_weight_lower_bounds``.

    Whatever subset of the optional terms is active, a frame cost is at least the
    always-active terms' weighted sum divided by the largest possible total weight (every
    optional term active, and the flag term): the optional terms add non-negative values
    and the flag term a non-negative one. So the plain ``grouped_cost_lower_bounds`` over
    the always-active terms, scaled by ``W_always / W_total``, is a lower bound. It is
    looser than ``variable_weight_lower_bounds`` but runs on the fast kernel, so a search
    can use it first and pay for the exact variable-weight bound only on what it keeps.
    """

    always = [t for t in terms if t.kind != "rms_if_defined"]
    if not always:
        return np.zeros(candidates.shape[2])
    w_always = sum(float(t.weight) for t in always)
    w_total = sum(float(t.weight) for t in terms) + (float(flag_weight) if has_flags else 0.0)
    if w_always <= 0.0:
        return np.zeros(candidates.shape[2])
    bounds = grouped_cost_lower_bounds(query, candidates, always, window, threads=threads)
    result: NDArray[np.float64] = bounds * (w_always / w_total) * SAFETY_FACTOR
    return result


@numba.njit(cache=True)
def _term_bound(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    candidates: NDArray[np.float64],
    j: int,
    b: int,
    columns: NDArray[np.int64],
    start: int,
    end: int,
    kind: int,
) -> float:
    """One term on the envelope gaps for candidate b at frame j (NaN if it has NaN)."""

    squares = 0.0
    for t in range(start, end):
        c = columns[t]
        v = candidates[j, c, b]
        if v != v:
            return np.nan
        gap = max(v - upper[j, c], lower[j, c] - v, 0.0)
        squares += gap * gap
    mean = squares if kind == 1 else squares / (end - start)
    return float(np.sqrt(mean))


@numba.njit(cache=True)
def _kernel(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    defined: NDArray[np.bool_],
    any_true: NDArray[np.bool_],
    any_false: NDArray[np.bool_],
    candidates: NDArray[np.float64],
    candidate_flags: NDArray[np.bool_],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    flag_weight: float,
    has_flags: bool,
    rows: NDArray[np.int64],
) -> NDArray[np.float64]:
    """sum_j frame_bound(j) / n per candidate in ``rows`` (see the module docstring)."""

    result = np.empty(len(rows))
    _bounds_range(
        lower,
        upper,
        defined,
        any_true,
        any_false,
        candidates,
        candidate_flags,
        columns,
        starts,
        weights,
        kinds,
        flag_weight,
        has_flags,
        rows,
        0,
        len(result),
        result,
    )
    return result


@numba.njit(cache=True, parallel=True)
def _parallel_kernel(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    defined: NDArray[np.bool_],
    any_true: NDArray[np.bool_],
    any_false: NDArray[np.bool_],
    candidates: NDArray[np.float64],
    candidate_flags: NDArray[np.bool_],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    flag_weight: float,
    has_flags: bool,
    rows: NDArray[np.int64],
    chunks: int,
) -> NDArray[np.float64]:
    """``_kernel`` with ``rows`` split into ``chunks`` contiguous ranges, bounded in
    parallel (each range by the same code, so the values are identical)."""

    batch = len(rows)
    result = np.empty(batch)
    size = (batch + chunks - 1) // chunks
    for c in numba.prange(chunks):
        begin = c * size
        end = min(batch, begin + size)
        if begin < end:
            _bounds_range(
                lower,
                upper,
                defined,
                any_true,
                any_false,
                candidates,
                candidate_flags,
                columns,
                starts,
                weights,
                kinds,
                flag_weight,
                has_flags,
                rows,
                begin,
                end,
                result,
            )
    return result


@numba.njit(cache=True)
def _bounds_range(
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    defined: NDArray[np.bool_],
    any_true: NDArray[np.bool_],
    any_false: NDArray[np.bool_],
    candidates: NDArray[np.float64],
    candidate_flags: NDArray[np.bool_],
    columns: NDArray[np.int64],
    starts: NDArray[np.int64],
    weights: NDArray[np.float64],
    kinds: NDArray[np.int64],
    flag_weight: float,
    has_flags: bool,
    rows: NDArray[np.int64],
    begin: int,
    end: int,
    result: NDArray[np.float64],
) -> None:
    """Write the bounds of candidates ``rows[begin:end]`` into ``result[begin:end]``."""

    n = candidates.shape[0]
    groups = weights.shape[0]
    optional_bound = np.empty(groups)
    optional_weight = np.empty(groups)
    for p in range(begin, end):
        b = rows[p]
        total = 0.0
        never_prune = False
        for j in range(n):
            num = 0.0
            den = 0.0
            m = 0  # possibly-active optional terms
            for g in range(groups):
                value = _term_bound(
                    lower, upper, candidates, j, b, columns, starts[g], starts[g + 1], kinds[g]
                )
                if kinds[g] == 2:  # rms_if_defined: undefined in either frame -> never active
                    if value == value and defined[j, g]:
                        # insertion sort by bound, ascending
                        k = m
                        while k > 0 and optional_bound[k - 1] > value:
                            optional_bound[k] = optional_bound[k - 1]
                            optional_weight[k] = optional_weight[k - 1]
                            k -= 1
                        optional_bound[k] = value
                        optional_weight[k] = weights[g]
                        m += 1
                elif value != value:
                    never_prune = True
                else:
                    num += weights[g] * value
                    den += weights[g]
            if has_flags:
                flag = candidate_flags[j, b]
                differs_from_all = (flag and not any_true[j]) or (not flag and not any_false[j])
                num += flag_weight * (1.0 if differs_from_all else 0.0)
                den += flag_weight
            for k in range(m):  # add the optional terms that pull the mean down
                if den > 0.0 and optional_bound[k] * den >= num:
                    break
                num += optional_weight[k] * optional_bound[k]
                den += optional_weight[k]
            if den > 0.0:
                total += num / den
        result[p] = -np.inf if never_prune else total / n
