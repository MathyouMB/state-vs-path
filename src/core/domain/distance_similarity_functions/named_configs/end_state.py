"""``end_state``: one state per situation, each feature divided by its spread over the corpus
(``docs/methods/end_state.md``)."""

from distance_similarity_functions.composed import STATE_FRAMES

from . import end_state_fit as fitted
from .config_types import DistanceConfig
from .settings import EQUAL_WEIGHT

END_STATE = DistanceConfig(
    name="end_state",
    time={"kind": "end_state", "state_frames": STATE_FRAMES},
    frame_cost="euclidean",
    groups=[
        {
            "group": "ball_position",
            "weight": EQUAL_WEIGHT,
            "features": {
                "ball_x": {"scale": fitted.BALL_X_SPREAD_M},
                "ball_y": {"scale": fitted.BALL_Y_SPREAD_M},
            },
        },
        {
            "group": "ball_motion",
            "weight": EQUAL_WEIGHT,
            "features": {
                "ball_velocity_x": {"scale": fitted.BALL_VELOCITY_X_SPREAD_MS},
                "ball_velocity_y": {"scale": fitted.BALL_VELOCITY_Y_SPREAD_MS},
                "ball_speed": {"scale": fitted.BALL_SPEED_SPREAD_MS},
            },
        },
        {
            "group": "pitch_context",
            "weight": EQUAL_WEIGHT,
            "features": {
                "goal_distance": {"scale": fitted.GOAL_DISTANCE_SPREAD_M},
                "goal_angle": {"scale": fitted.GOAL_ANGLE_SPREAD_RAD},
                "touchline_distance": {"scale": fitted.TOUCHLINE_DISTANCE_SPREAD_M},
            },
        },
        {
            "group": "team_centroids",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_centroid_x": {"scale": fitted.ATT_CENTROID_X_SPREAD_M},
                "att_centroid_y": {"scale": fitted.ATT_CENTROID_Y_SPREAD_M},
                "def_centroid_x": {"scale": fitted.DEF_CENTROID_X_SPREAD_M},
                "def_centroid_y": {"scale": fitted.DEF_CENTROID_Y_SPREAD_M},
            },
        },
        {
            "group": "team_compactness",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_compactness": {"scale": fitted.ATT_COMPACTNESS_SPREAD_M},
                "def_compactness": {"scale": fitted.DEF_COMPACTNESS_SPREAD_M},
            },
        },
        {
            "group": "team_extent",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_width": {"scale": fitted.ATT_WIDTH_SPREAD_M},
                "def_width": {"scale": fitted.DEF_WIDTH_SPREAD_M},
                "att_depth": {"scale": fitted.ATT_DEPTH_SPREAD_M},
                "def_depth": {"scale": fitted.DEF_DEPTH_SPREAD_M},
            },
        },
        {
            "group": "defensive_line",
            "weight": EQUAL_WEIGHT,
            "features": {
                "def_deepest_outfield_x": {"scale": fitted.DEF_DEEPEST_OUTFIELD_X_SPREAD_M}
            },
        },
        {
            "group": "attacking_line",
            "weight": EQUAL_WEIGHT,
            "features": {"att_most_advanced_x": {"scale": fitted.ATT_MOST_ADVANCED_X_SPREAD_M}},
        },
        {
            "group": "team_motion",
            "weight": EQUAL_WEIGHT,
            "features": {
                "att_centroid_velocity_x": {"scale": fitted.ATT_CENTROID_VELOCITY_X_SPREAD_MS},
                "att_centroid_velocity_y": {"scale": fitted.ATT_CENTROID_VELOCITY_Y_SPREAD_MS},
                "def_centroid_velocity_x": {"scale": fitted.DEF_CENTROID_VELOCITY_X_SPREAD_MS},
                "def_centroid_velocity_y": {"scale": fitted.DEF_CENTROID_VELOCITY_Y_SPREAD_MS},
            },
        },
        {
            "group": "around_ball_context",
            "weight": EQUAL_WEIGHT,
            "features": {
                "nearest_defender_distance": {"scale": fitted.NEAREST_DEFENDER_DISTANCE_SPREAD_M},
                "nearest_attacker_distance": {"scale": fitted.NEAREST_ATTACKER_DISTANCE_SPREAD_M},
                "defenders_within_5m": {"scale": fitted.DEFENDERS_WITHIN_5M_SPREAD},
                "defenders_within_10m": {"scale": fitted.DEFENDERS_WITHIN_10M_SPREAD},
                "attackers_within_10m": {"scale": fitted.ATTACKERS_WITHIN_10M_SPREAD},
                "defenders_goal_side": {"scale": fitted.DEFENDERS_GOAL_SIDE_SPREAD},
                "attackers_ahead_of_ball": {"scale": fitted.ATTACKERS_AHEAD_OF_BALL_SPREAD},
                "defenders_in_shooting_cone": {"scale": fitted.DEFENDERS_IN_SHOOTING_CONE_SPREAD},
            },
        },
        {
            "group": "defensive_pressure",
            "weight": EQUAL_WEIGHT,
            "features": {
                "pressure": {"scale": fitted.PRESSURE_SPREAD_M, "fill": fitted.PRESSURE_FILL_M},
            },
        },
        {
            "group": "offensive_support",
            "weight": EQUAL_WEIGHT,
            "features": {
                "support_nearest": {
                    "scale": fitted.SUPPORT_NEAREST_SPREAD_M,
                    "fill": fitted.SUPPORT_NEAREST_FILL_M,
                },
                "support_mean3": {
                    "scale": fitted.SUPPORT_MEAN3_SPREAD_M,
                    "fill": fitted.SUPPORT_MEAN3_FILL_M,
                },
            },
        },
        {
            "group": "closing_speed",
            "weight": EQUAL_WEIGHT,
            "features": {
                "closing_speed": {
                    "scale": fitted.CLOSING_SPEED_SPREAD_MS,
                    "fill": fitted.CLOSING_SPEED_FILL_MS,
                },
            },
        },
        {
            "group": "carrier_status",
            "weight": EQUAL_WEIGHT,
            "features": {"carrier_assigned": {"scale": fitted.CARRIER_ASSIGNED_SPREAD}},
        },
    ],
)
