"""Situations cut from possessions (5 s by default): the observed prefix and its continuation.

Each eligible possession yields one observation prefix: its first ``prefix_seconds`` of
tracking at the native rate. The rest of the possession is returned separately as the
continuation, so the Situation never contains future observations.

By default a prefix with any missing ball observation is rejected (see
MAX_MISSING_BALL_FRACTION); the thresholds are parameters of extract_situations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from soccer_situation_domain.situation import Situation
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

from .possessions import PossessionSegment, slice_tracking

PREFIX_SECONDS = 5.0
# Prototype default: any missing ball frame rejects the prefix, because BallDTWDistance
# rejects NaN rather than interpolating. Loosen these once gaps are handled downstream.
MAX_MISSING_BALL_FRACTION = 0.0
MAX_BALL_GAP_SECONDS = 0.0

BallRejection = Literal["ball_missing_at_prefix_end", "ball_missing_fraction", "ball_gap_too_long"]
Rejection = Literal["too_short"] | BallRejection


@dataclass(frozen=True)
class SituationWindow:
    """An observation prefix (the Situation) and what followed it in the same possession."""

    situation: Situation
    continuation: TrackingSequence
    segment: PossessionSegment
    prefix_start_frame: int
    prefix_end_frame: int  # inclusive


@dataclass(frozen=True)
class SituationExtraction:
    windows: tuple[SituationWindow, ...]
    rejections: Counter[Rejection] = field(default_factory=Counter)


def _longest_run(mask: np.ndarray) -> int:
    longest = run = 0
    for value in mask:
        run = run + 1 if value else 0
        longest = max(longest, run)
    return longest


def ball_rejection(
    ball: np.ndarray,
    max_missing_fraction: float = MAX_MISSING_BALL_FRACTION,
    max_gap_frames: int = round(MAX_BALL_GAP_SECONDS / FRAME_SECONDS),
) -> BallRejection | None:
    """Why a prefix's ball track is unusable, or None if it is usable."""

    missing = np.isnan(ball[:, 0])
    if missing[-1]:
        return "ball_missing_at_prefix_end"
    if missing.mean() > max_missing_fraction:
        return "ball_missing_fraction"
    if _longest_run(missing) > max_gap_frames:
        return "ball_gap_too_long"
    return None


def situation_id(possession_id: str, prefix_seconds: float = PREFIX_SECONDS) -> str:
    """The ID ``extract_situations`` gives the situation cut from a possession."""

    return f"{possession_id}-prefix{prefix_seconds:g}s"


def cut_window(segment: PossessionSegment, frames: int, window_id: str) -> SituationWindow:
    """The possession's first ``frames`` frames as the situation ``window_id``, then the rest
    of it as the continuation."""

    possession = segment.possession
    tracking = possession.tracking
    return SituationWindow(
        situation=Situation(
            id=window_id,
            match_id=possession.match_id,
            period=possession.period,
            tracking=slice_tracking(tracking, 0, frames),
        ),
        continuation=slice_tracking(tracking, frames, len(tracking.timestamps)),
        segment=segment,
        prefix_start_frame=segment.start_frame,
        prefix_end_frame=segment.start_frame + frames - 1,
    )


def extract_situations(
    segments: list[PossessionSegment],
    prefix_seconds: float = PREFIX_SECONDS,
    max_missing_ball_fraction: float = MAX_MISSING_BALL_FRACTION,
    max_ball_gap_seconds: float = MAX_BALL_GAP_SECONDS,
) -> SituationExtraction:
    """One observation prefix per eligible possession; every other possession gets a reason."""

    prefix_frames = round(prefix_seconds / FRAME_SECONDS)
    max_gap_frames = round(max_ball_gap_seconds / FRAME_SECONDS)
    windows: list[SituationWindow] = []
    rejections: Counter[Rejection] = Counter()

    for segment in segments:
        possession = segment.possession
        if len(possession.tracking.timestamps) < prefix_frames:
            rejections["too_short"] += 1
            continue
        window = cut_window(segment, prefix_frames, situation_id(possession.id, prefix_seconds))
        reason = ball_rejection(
            window.situation.tracking.ball, max_missing_ball_fraction, max_gap_frames
        )
        if reason:
            rejections[reason] += 1
            continue
        windows.append(window)
    return SituationExtraction(windows=tuple(windows), rejections=rejections)
