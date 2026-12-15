"""``ball``: the ball's positions in metres, along a DTW path (``docs/methods/ball.md``)."""

from distance_similarity_functions.checks import DEFAULT_WINDOW_FRAMES

from .config_types import DistanceConfig
from .settings import EQUAL_WEIGHT, METRE

BALL = DistanceConfig(
    name="ball",
    time={"kind": "dtw", "band_frames": DEFAULT_WINDOW_FRAMES, "last_frames": None},
    frame_cost="euclidean",
    groups=[
        {
            "group": "ball_position",
            "weight": EQUAL_WEIGHT,
            "features": {"ball_x": {"scale": METRE}, "ball_y": {"scale": METRE}},
        },
    ],
)
