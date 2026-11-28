"""How many threads the compiled DTW and lower-bound kernels may use."""

from __future__ import annotations

import numba

# numba's thread count before anything lowers it: the core count, or NUMBA_NUM_THREADS.
MAX_THREADS = numba.get_num_threads()
CHUNKS_PER_THREAD = 4  # ranges per thread, so a slow thread does not hold up the rest


def max_threads() -> int:
    """The most threads the compiled kernels can use on this machine."""

    return MAX_THREADS


def check_threads(threads: int) -> None:
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be a positive integer, got {threads!r}")
    if threads > max_threads():
        raise ValueError(f"threads must be at most {max_threads()} on this machine, got {threads}")
