"""In-memory cache of loaded matches, shared by the dataset loaders.

Parsing a match takes seconds (Metrica) to tens of seconds (IDSSE), and the pipeline
and tests load the same match many times. Each loader keeps one ``MatchCache``.

A cached match is returned as the same object to every caller, keyed on the source
files' paths, sizes and modification times, so editing a file forces a reload. Because
callers share it, every array in a cached match is made read-only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from soccer_situation_domain.match import Match, freeze

DEFAULT_SIZE = 4  # matches kept per loader; one match is roughly 70-150 MB

type CacheKey = tuple[tuple[str, int, int], ...]


def file_key(paths: Sequence[Path]) -> CacheKey:
    """Identity of a match's source files: resolved path, size and modification time."""

    return tuple(
        (str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths
    )


class MatchCache[M: Match]:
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
