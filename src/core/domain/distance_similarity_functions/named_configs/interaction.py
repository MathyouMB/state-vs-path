"""``interaction``: ``multi_agent``'s groups and the players around the ball carrier, along a
DTW path, with the carrier flag off (``docs/methods/interaction.md``)."""

from distance_similarity_functions.checks import DEFAULT_WINDOW_FRAMES
from distance_similarity_functions.features.scales import (
    HALF_DIAGONAL_M,
    PLAYER_SPRINT_MS,
    PRESSING_RANGE_M,
    SHARE,
    SHORT_PASS_M,
)
from soccer_situation_domain import PITCH_LENGTH_M, PITCH_WIDTH_M

from .config_types import DistanceConfig
from .settings import EQUAL_WEIGHT, NO_WEIGHT

INTERACTION = DistanceConfig(
    name="interaction",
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
        {
            "group": "defensive_pressure",
            "weight": EQUAL_WEIGHT,
            "features": {"pressure": {"scale": PRESSING_RANGE_M}},
        },
        {
            "group": "offensive_support",
            "weight": EQUAL_WEIGHT,
            "features": {
                "support_nearest": {"scale": SHORT_PASS_M},
                "support_mean3": {"scale": SHORT_PASS_M},
            },
        },
        {
            "group": "closing_speed",
            "weight": EQUAL_WEIGHT,
            "features": {"closing_speed": {"scale": PLAYER_SPRINT_MS}},
        },
        {
            "group": "carrier_status",
            "weight": NO_WEIGHT,
            "features": {"carrier_assigned": {"scale": SHARE}},
        },
    ],
)
