"""The moment being searched: the possession in progress in a recorded match (P4-c, D19).

``LiveMatch.query_at(period, row)`` is the possession in progress, from its first frame to
``row`` (at most 5 s), oriented like the corpus situations, or a ``NoQuery`` that says why
there is nothing to search. Why it works this way: ``docs/methods/precedent_search.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

from pitch_orientation.attacking_direction import (
    infer_attacking_directions,
    normalize_window,
    orient_tracking,
)
from segmentation.possessions import PossessionSegment, segment_possessions, slice_tracking
from segmentation.situations import PREFIX_SECONDS, SituationWindow, ball_rejection, situation_id
from soccer_situation_domain.match import Match
from soccer_situation_domain.situation import Situation, SituationKey
from soccer_situation_domain.tracking import FRAME_SECONDS

PREFIX_FRAMES = round(PREFIX_SECONDS / FRAME_SECONDS)  # 125: a corpus situation's length
MIN_PREFIX_SECONDS = 1.0
MIN_PREFIX_FRAMES = round(MIN_PREFIX_SECONDS / FRAME_SECONDS)


@dataclass(frozen=True)
class LiveQuery:
    """The current possession's first ``frames`` frames, ready to search with."""

    situation: Situation  # oriented: the possessing team attacks +x
    team: str  # "Home" | "Away", in possession
    possession_id: str
    period: int
    start_row: int  # the possession's first and last rows in the period
    end_row: int
    frames: int  # how much of it is in the query (up to PREFIX_FRAMES)
    corpus_key: SituationKey  # the key this possession's 5 s situation has in a corpus

    @property
    def complete(self) -> bool:
        """True once the query is the whole 5 s situation, so the forecast is final."""

        return self.frames == PREFIX_FRAMES


@dataclass(frozen=True)
class NoQuery:
    """Why there is nothing to search with at this moment."""

    reason: str
    possession_id: str | None = None
    start_row: int | None = None
    frames: int = 0


class LiveMatch:
    """A match being watched: its possessions and attacking directions, worked out once."""

    def __init__(self, match: Match) -> None:
        self.match = match
        self.directions = infer_attacking_directions(match.tracking)
        self.segments = segment_possessions(match)
        self._by_period: dict[int, list[tuple[int, int, PossessionSegment]]] = {}
        for segment in self.segments:
            period = segment.possession.period
            first = int(match.frames[period][0])
            start, end = segment.start_frame - first, segment.end_frame - first
            self._by_period.setdefault(period, []).append((start, end, segment))

    def possessions(self, period: int | None = None) -> list[tuple[int, int, PossessionSegment]]:
        """``(start_row, end_row, segment)`` for each possession (of ``period``), in order."""

        if period is not None:
            return list(self._by_period.get(period, []))
        return [p for rows in self._by_period.values() for p in rows]

    def query_at(
        self, period: int, row: int, min_frames: int = MIN_PREFIX_FRAMES
    ) -> LiveQuery | NoQuery:
        """The query when the playhead is at ``row`` of ``period``: the possession in
        progress, from its first frame up to and including ``row`` (at most 5 s)."""

        if period not in self.match.tracking:
            raise KeyError(f"{self.match.match_id} has no period {period}")
        current = self._possession_at(period, row)
        if current is None:
            return NoQuery("no possession: the ball is dead or between teams")
        start, end, segment = current
        possession = segment.possession
        frames = min(row - start + 1, PREFIX_FRAMES)
        if frames < min_frames:
            seen, wanted = frames * FRAME_SECONDS, min_frames * FRAME_SECONDS
            return NoQuery(
                f"waiting for {wanted:g} s of the possession ({seen:.1f} s so far)",
                possession.id,
                start,
                frames,
            )
        prefix = slice_tracking(possession.tracking, 0, frames)
        rejected = ball_rejection(prefix.ball)
        if rejected:
            return NoQuery(
                f"cannot search: {rejected.replace('_', ' ')}", possession.id, start, frames
            )
        direction = self.directions.get((period, possession.team_id))
        if direction is None:
            return NoQuery("cannot search: no attacking direction for this team", possession.id)
        situation = Situation(
            id=f"{possession.id}-live{frames}",
            match_id=possession.match_id,
            period=period,
            tracking=orient_tracking(prefix, direction),
        )
        return LiveQuery(
            situation=situation,
            team=possession.team_id,
            possession_id=possession.id,
            period=period,
            start_row=start,
            end_row=end,
            frames=frames,
            corpus_key=(possession.match_id, situation_id(possession.id)),
        )

    def _possession_at(self, period: int, row: int) -> tuple[int, int, PossessionSegment] | None:
        """``(start_row, end_row, segment)`` of the possession in progress at ``row`` of
        ``period`` (the last one, if several are), or None between possessions."""

        current = None
        for start, end, segment in self._by_period.get(period, []):
            if start <= row <= end:
                current = (start, end, segment)
            elif start > row:
                break
        return current

    def window(self, period: int, start_row: int, frames: int) -> SituationWindow:
        """The possession that starts at ``start_row`` of ``period``, oriented so its team
        attacks +x: its first ``frames`` frames, then the rest of it as the continuation."""

        segment = self._possession_starting_at(period, start_row)
        possession = segment.possession
        length = len(possession.tracking.timestamps)
        observed = min(frames, length)
        cut = SituationWindow(
            situation=Situation(
                id=situation_id(possession.id),
                match_id=possession.match_id,
                period=period,
                tracking=slice_tracking(possession.tracking, 0, observed),
            ),
            continuation=slice_tracking(possession.tracking, observed, length),
            segment=segment,
            prefix_start_frame=segment.start_frame,
            prefix_end_frame=segment.start_frame + observed - 1,
        )
        return normalize_window(cut, self.directions)

    def _possession_starting_at(self, period: int, start_row: int) -> PossessionSegment:
        """The possession that starts at ``start_row`` of ``period``; KeyError if none does."""

        segment = next(
            (
                segment
                for start, _, segment in self._by_period.get(period, [])
                if start == start_row
            ),
            None,
        )
        if segment is None:
            raise KeyError(f"no possession starts at row {start_row} of period {period}")
        return segment
