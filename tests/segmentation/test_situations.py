import numpy as np

from segmentation.possessions import PossessionSegment
from segmentation.situations import cut_window
from soccer_situation_domain.situation import Possession
from soccer_situation_domain.tracking import TrackingSequence

START_FRAME = 1000


def segment(frames: int) -> PossessionSegment:
    """A possession of ``frames`` frames whose ball is at x = 0, 1, 2, ..."""
    tracking = TrackingSequence(
        timestamps=np.arange(frames) * 0.04,
        ball=np.column_stack([np.arange(frames, dtype=np.float64), np.zeros(frames)]),
        home_players=np.zeros((frames, 11, 2)),
        away_players=np.zeros((frames, 11, 2)),
    )
    return PossessionSegment(
        possession=Possession("M-P2-0000", "M", 2, "Home", tracking),
        start_frame=START_FRAME,
        end_frame=START_FRAME + frames - 1,
        events=(),
        start_reason="RECOVERY",
        end_reason="period_end",
    )


def test_cut_window_splits_the_possession_after_the_given_frames() -> None:
    possession = segment(frames=10)

    window = cut_window(possession, 4, "M-P2-0000-cut")

    assert window.situation.id == "M-P2-0000-cut"
    assert (window.situation.match_id, window.situation.period) == ("M", 2)
    assert window.situation.tracking.ball[:, 0].tolist() == [0, 1, 2, 3]
    assert window.continuation.ball[:, 0].tolist() == [4, 5, 6, 7, 8, 9]
    assert window.segment is possession
    assert (window.prefix_start_frame, window.prefix_end_frame) == (START_FRAME, START_FRAME + 3)


def test_cut_window_of_the_whole_possession_has_an_empty_continuation() -> None:
    possession = segment(frames=10)

    window = cut_window(possession, 10, "whole")

    assert len(window.situation.tracking.timestamps) == 10
    assert len(window.continuation.timestamps) == 0
    assert window.prefix_end_frame == possession.end_frame
