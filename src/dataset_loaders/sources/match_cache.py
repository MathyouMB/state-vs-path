"""In-memory cache of loaded matches, shared by the dataset loaders.

Parsing a match takes seconds (Metrica) to tens of seconds (IDSSE), and the pipeline
and tests load the same match many times. Each loader keeps one ``MatchCache``.

A cached match is returned as the same object to every caller, keyed on the source
files' paths, sizes and modification times, so editing a file forces a reload. Because
callers share it, every array in a cached match is made read-only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from soccer_situation_domain.tracking import TrackingSequence

DEFAULT_SIZE = 4  # matches kept per loader; one match is roughly 70-150 MB

type CacheKey = tuple[tuple[str, int, int], ...]


class LoadedMatch(Protocol):
    @property
    def tracking(self) -> Mapping[int, TrackingSequence]: ...

    @property
    def frames(self) -> Mapping[int, NDArray[np.int64]]: ...


def file_key(paths: Sequence[Path]) -> CacheKey:
    """Identity of a match's source files: resolved path, size and modification time."""

    return tuple(
        (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths
    )


def freeze[M: LoadedMatch](match: M) -> M:
    """Make every array in the match read-only, so shared copies cannot be corrupted."""

    for tracking in match.tracking.values():
        for array in (
            tracking.timestamps,
            tracking.ball,
            tracking.home_players,
            tracking.away_players,
        ):
            array.flags.writeable = False
    for frame_ids in match.frames.values():
        frame_ids.flags.writeable = False
    return match


class MatchCache[M: LoadedMatch]:
    """Keep the most recently loaded matches; evict the oldest beyond ``size``."""

    def __init__(self, size: int = DEFAULT_SIZE) -> None:
        self._size = size
        self._entries: dict[CacheKey, M] = {}

    def get(self, paths: Sequence[Path], load: Callable[[], M]) -> M:
        """The cached match for these source files, calling ``load`` on a miss."""

        key = file_key(paths)
        if key not in self._entries:
            if len(self._entries) >= self._size:
                del self._entries[next(iter(self._entries))]
            self._entries[key] = freeze(load())
        return self._entries[key]
