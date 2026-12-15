"""``multi_agent``: the ball and both teams' shape, each feature on a whole-pitch scale, along a
DTW path (``docs/methods/multi_agent.md``)."""

from distance_similarity_functions.checks import DEFAULT_WINDOW_FRAMES
from distance_similarity_functions.features.scales import HALF_DIAGONAL_M
from soccer_situation_domain import PITCH_LENGTH_M, PITCH_WIDTH_M

from .config_types import DistanceConfig
from .settings import EQUAL_WEIGHT

MULTI_AGENT = DistanceConfig(
    name="multi_agent",
    time={"kind": "dtw", "band_frames": DEFAULT_WINDOW_FRAMES, "last_frames": None},
    frame_cost="weighted_rms",
    groups=[
        {
            "group": "ball_position",
            "weight": EQUAL_WEIGHT,
            "features": {"ball_x": {"scale": PITCH_LENGTH_M}, "ball_y": {"scale": PITCH_WIDTH_M}},
        },
        {
            "group": "team_centroids",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_centroid_x": {"scale": PITCH_LENGTH_M},
                "att_centroid_y": {"scale": PITCH_WIDTH_M},
                "def_centroid_x": {"scale": PITCH_LENGTH_M},
                "def_centroid_y": {"scale": PITCH_WIDTH_M},
            },
        },
        {
            "group": "team_compactness",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_compactness": {"scale": HALF_DIAGONAL_M},
                "def_compactness": {"scale": HALF_DIAGONAL_M},
            },
        },
        {
            "group": "team_extent",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_width": {"scale": PITCH_WIDTH_M},
                "def_width": {"scale": PITCH_WIDTH_M},
                "att_depth": {"scale": PITCH_LENGTH_M},
                "def_depth": {"scale": PITCH_LENGTH_M},
            },
        },
        {
            "group": "defensive_line",
            "weight": EQUAL_WEIGHT,
            "features": {"def_deepest_outfield_x": {"scale": PITCH_LENGTH_M}},
        },
    ],
)
