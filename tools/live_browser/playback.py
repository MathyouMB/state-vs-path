"""Playback: the match list, one match's overview, and slices of its tracking.

Matches are read from a prepared corpus (``dataset_loaders.prepared``). Everything here is
plain data (dicts and bytes), so the HTTP layer in ``server.py`` only routes and encodes.

Frames are addressed by **row index within a period** (0 .. n_frames - 1), not by the
provider's frame numbers, so the page never needs to know where a dataset's numbering
starts. Event and possession frames are converted to row indices here.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dataset_loaders.prepared import PreparedMatch, list_prepared
from segmentation.possessions import segment_possessions
from soccer_situation_domain.match import Match
from soccer_situation_domain.tracking import FRAME_RATE_HZ

# A tracking chunk is float32, little-endian, shaped (frames, 1 + n_home + n_away, 2):
# per frame the ball, then the home slots, then the away slots, each as (x, y) in metres.
# NaN means not tracked (or a player not on the pitch).
CHUNK_DTYPE = np.dtype("<f4")
MAX_CHUNK_FRAMES = 25 * 120  # two minutes; the page asks for 30 s at a time


class UnknownMatchError(KeyError):
    """No prepared match with that dataset and match ID."""


class Corpus:
    """A prepared corpus on disk, with the most recently opened matches kept in memory.

    ``synthetic_dir`` optionally adds prepared synthetic play (``stratalign prepare
    --synthetic``), which can be watched like any match but is not part of the corpus.
    A PFF match is about 120 MB of arrays, so only ``cache_size`` matches are kept.
    Safe to share between the server's request threads.
    """

    def __init__(
        self, corpus_dir: Path, cache_size: int = 2, synthetic_dir: Path | None = None
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.synthetic_dir = None if synthetic_dir is None else Path(synthetic_dir)
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple[str, str], Match] = OrderedDict()
        self._lock = threading.Lock()

    def matches(self) -> list[PreparedMatch]:
        return list_prepared(self.corpus_dir) + self.synthetic_matches()

    def synthetic_matches(self) -> list[PreparedMatch]:
        return [] if self.synthetic_dir is None else list_prepared(self.synthetic_dir)

    def synthetic_datasets(self) -> list[str]:
        """The datasets of synthetic play that can be watched."""

        return list(dict.fromkeys(m.dataset for m in self.synthetic_matches()))

    def listing(self) -> list[dict[str, str]]:
        """Every prepared match, by dataset then match ID."""

        return [{"dataset": m.dataset, "match_id": m.match_id} for m in self.matches()]

    def _find(self, dataset: str, match_id: str) -> PreparedMatch:
        # Look the match up in the listing rather than joining the names into a path, so a
        # request can only ever reach a folder that list_prepared found.
        for m in self.matches():
            if m.dataset == dataset and m.match_id == match_id:
                return m
        raise UnknownMatchError(f"{dataset}/{match_id}")

    def load(self, dataset: str, match_id: str) -> Match:
        key = (dataset, match_id)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            match = self._find(dataset, match_id).load()
            self._cache[key] = match
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return match

    def overview(self, dataset: str, match_id: str) -> dict[str, Any]:
        return match_overview(self.load(dataset, match_id), dataset)

    def chunk(self, dataset: str, match_id: str, period: int, start: int, count: int) -> bytes:
        return tracking_chunk(self.load(dataset, match_id), period, start, count)


def _row(frames: NDArray[np.int64], frame: int) -> int:
    """The row of ``frame`` in a period's frame numbers, clipped into the period."""

    index = int(np.searchsorted(frames, frame, side="left"))
    return min(max(index, 0), len(frames) - 1)


def match_overview(match: Match, dataset: str) -> dict[str, Any]:
    """Everything the page needs about a match except the tracking itself.

    ``periods`` gives each period's length and slot counts (needed to decode its chunks).
    ``events`` and ``possessions`` give row indices within their period.
    """

    periods = []
    for p in sorted(match.tracking):
        seq = match.tracking[p]
        periods.append(
            {
                "period": p,
                "n_frames": len(seq.timestamps),
                "n_home": seq.home_players.shape[1],
                "n_away": seq.away_players.shape[1],
                "first_timestamp": float(seq.timestamps[0]) if len(seq.timestamps) else 0.0,
                "ball_tracked": float(np.mean(~np.isnan(seq.ball[:, 0]))) if len(seq.ball) else 0.0,
            }
        )

    events = []
    for e in match.events:
        if e.period not in match.frames:
            continue
        frames = match.frames[e.period]
        events.append(
            {
                "team": e.team,
                "type": e.type.value,
                "period": e.period,
                "start": _row(frames, e.start_frame),
                "end": None if e.end_frame is None else _row(frames, e.end_frame),
            }
        )

    possessions = []
    for s in segment_possessions(match):
        frames = match.frames[s.possession.period]
        possessions.append(
            {
                "team": s.possession.team_id,
                "period": s.possession.period,
                "start": _row(frames, s.start_frame),
                "end": _row(frames, s.end_frame),
                "start_reason": s.start_reason,
                "end_reason": s.end_reason,
            }
        )

    return {
        "dataset": dataset,
        "match_id": match.match_id,
        "frame_rate_hz": FRAME_RATE_HZ,
        "periods": periods,
        "events": events,
        "possessions": possessions,
    }


def tracking_chunk(match: Match, period: int, start: int, count: int) -> bytes:
    """Rows ``start .. start + count`` of one period, encoded as described at ``CHUNK_DTYPE``.

    The slice is clipped to the period, so the last chunk may be shorter (or empty).
    """

    if period not in match.tracking:
        raise UnknownMatchError(f"{match.match_id} has no period {period}")
    if start < 0 or not 0 < count <= MAX_CHUNK_FRAMES:
        raise ValueError(f"bad slice: start={start}, count={count} (max {MAX_CHUNK_FRAMES})")
    seq = match.tracking[period]
    stop = start + count
    stacked = np.concatenate(
        [seq.ball[start:stop, None, :], seq.home_players[start:stop], seq.away_players[start:stop]],
        axis=1,
    )
    return np.ascontiguousarray(stacked, dtype=CHUNK_DTYPE).tobytes()
