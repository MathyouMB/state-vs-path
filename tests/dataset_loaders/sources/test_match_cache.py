from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from dataset_loaders.sources.match_cache import MatchCache
from soccer_situation_domain.tracking import TrackingSequence


@dataclass(frozen=True)
class FakeMatch:
    name: str
    tracking: dict[int, TrackingSequence] = field(
        default_factory=lambda: {
            1: TrackingSequence(
                np.zeros(3), np.zeros((3, 2)), np.zeros((3, 1, 2)), np.zeros((3, 1, 2))
            )
        }
    )
    frames: dict[int, NDArray[np.int64]] = field(
        default_factory=lambda: {1: np.arange(3, dtype=np.int64)}
    )


def _files(tmp_path: Path, name: str) -> list[Path]:
    path = tmp_path / name
    path.write_text(name)
    return [path]


def test_hit_returns_the_same_object_without_reloading(tmp_path: Path) -> None:
    cache: MatchCache[FakeMatch] = MatchCache()
    files = _files(tmp_path, "a")
    calls: list[str] = []

    def load() -> FakeMatch:
        calls.append("a")
        return FakeMatch("a")

    first = cache.get(files, load)
    second = cache.get(files, load)

    assert second is first
    assert calls == ["a"]


def test_changed_file_is_reloaded(tmp_path: Path) -> None:
    cache: MatchCache[FakeMatch] = MatchCache()
    files = _files(tmp_path, "a")
    first = cache.get(files, lambda: FakeMatch("v1"))

    files[0].write_text("longer contents")
    reloaded = cache.get(files, lambda: FakeMatch("v2"))
    again = cache.get(files, lambda: FakeMatch("v3"))

    assert reloaded.name == "v2"
    assert again is not first


def test_oldest_entry_is_evicted_beyond_size(tmp_path: Path) -> None:
    cache: MatchCache[FakeMatch] = MatchCache(size=2)
    a, b, c = (_files(tmp_path, n) for n in "abc")
    cache.get(a, lambda: FakeMatch("a"))
    cache.get(b, lambda: FakeMatch("b"))
    cache.get(c, lambda: FakeMatch("c"))

    oldest = cache.get(a, lambda: FakeMatch("a reloaded"))
    newest = cache.get(c, lambda: FakeMatch("c reloaded"))

    assert oldest.name == "a reloaded"
    assert newest.name == "c"


def test_cached_arrays_are_read_only(tmp_path: Path) -> None:
    match = MatchCache[FakeMatch]().get(_files(tmp_path, "a"), lambda: FakeMatch("a"))
    seq = match.tracking[1]

    for array in (seq.timestamps, seq.ball, seq.home_players, seq.away_players, match.frames[1]):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 1
