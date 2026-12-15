"""The named distances, as configs (``docs/methods/distance_specs.md``, "Config files").

Each entry is in the form of a config file, written out in full, and ``NAMED_SPECS`` reads them with
``spec_from_mapping``, the same reader ``stratalign evaluate --distance-specs`` uses. Adding a
distance means adding an entry here, or a config file. Why each one is set as it is:
``docs/methods/ball_dtw.md``, ``multi_agent.md``, ``interaction.md`` and ``end_state.md``.
"""

from collections.abc import Mapping

from soccer_situation_domain import SituationKey

from .composed import ComposedDistance, DistanceSpec, distance_from_spec
from .spec_mapping import spec_from_mapping

NAMED_CONFIGS: dict[str, dict[str, object]] = {
    "ball": {
        "name": "ball",
        "time": {"kind": "dtw", "band_frames": 10, "last_frames": None},
        "frame_cost": "euclidean",
        "groups": [
            {
                "group": "ball_position",
                "weight": 1.0,
                "features": {"ball_x": {"scale": 1.0}, "ball_y": {"scale": 1.0}},
            },
        ],
    },
    "multi_agent": {
        "name": "multi_agent",
        "time": {"kind": "dtw", "band_frames": 10, "last_frames": None},
        "frame_cost": "weighted_rms",
        "groups": [
            {
                "group": "ball_position",
                "weight": 1.0,
                "features": {"ball_x": {"scale": 105.0}, "ball_y": {"scale": 68.0}},
            },
            {
                "group": "team_centroids",
                "weight": 1.0,
                "features": {
                    "att_centroid_x": {"scale": 105.0},
                    "att_centroid_y": {"scale": 68.0},
                    "def_centroid_x": {"scale": 105.0},
                    "def_centroid_y": {"scale": 68.0},
                },
            },
            {
                "group": "team_compactness",
                "weight": 1.0,
                "features": {
                    "att_compactness": {"scale": 62.5479815821422},
                    "def_compactness": {"scale": 62.5479815821422},
                },
            },
            {
                "group": "team_extent",
                "weight": 1.0,
                "features": {
                    "att_width": {"scale": 68.0},
                    "def_width": {"scale": 68.0},
                    "att_depth": {"scale": 105.0},
                    "def_depth": {"scale": 105.0},
                },
            },
            {
                "group": "defensive_line",
                "weight": 1.0,
                "features": {"def_deepest_outfield_x": {"scale": 105.0}},
            },
        ],
    },
    "interaction": {
        "name": "interaction",
        "time": {"kind": "dtw", "band_frames": 10, "last_frames": None},
        "frame_cost": "weighted_rms",
        "groups": [
            {
                "group": "ball_position",
                "weight": 1.0,
                "features": {"ball_x": {"scale": 105.0}, "ball_y": {"scale": 68.0}},
            },
            {
                "group": "team_centroids",
                "weight": 1.0,
                "features": {
                    "att_centroid_x": {"scale": 105.0},
                    "att_centroid_y": {"scale": 68.0},
                    "def_centroid_x": {"scale": 105.0},
                    "def_centroid_y": {"scale": 68.0},
                },
            },
            {
                "group": "team_compactness",
                "weight": 1.0,
                "features": {
                    "att_compactness": {"scale": 62.5479815821422},
                    "def_compactness": {"scale": 62.5479815821422},
                },
            },
            {
                "group": "team_extent",
                "weight": 1.0,
                "features": {
                    "att_width": {"scale": 68.0},
                    "def_width": {"scale": 68.0},
                    "att_depth": {"scale": 105.0},
                    "def_depth": {"scale": 105.0},
                },
            },
            {
                "group": "defensive_line",
                "weight": 1.0,
                "features": {"def_deepest_outfield_x": {"scale": 105.0}},
            },
            {
                "group": "defensive_pressure",
                "weight": 1.0,
                "features": {"pressure": {"scale": 10.0}},
            },
            {
                "group": "offensive_support",
                "weight": 1.0,
                "features": {"support_nearest": {"scale": 20.0}, "support_mean3": {"scale": 20.0}},
            },
            {
                "group": "closing_speed",
                "weight": 1.0,
                "features": {"closing_speed": {"scale": 10.0}},
            },
            {
                "group": "carrier_status",
                "weight": 0.0,
                "features": {"carrier_assigned": {"scale": 1.0}},
            },
        ],
    },
    "end_state": {
        "name": "end_state",
        "time": {"kind": "end_state", "state_frames": 5},
        "frame_cost": "euclidean",
        "groups": [
            {
                "group": "ball_position",
                "weight": 1.0,
                "features": {"ball_x": {"scale": 23.0}, "ball_y": {"scale": 19.0}},
            },
            {
                "group": "ball_motion",
                "weight": 1.0,
                "features": {
                    "ball_velocity_x": {"scale": 5.5},
                    "ball_velocity_y": {"scale": 6.3},
                    "ball_speed": {"scale": 5.1},
                },
            },
            {
                "group": "pitch_context",
                "weight": 1.0,
                "features": {
                    "goal_distance": {"scale": 21.0},
                    "goal_angle": {"scale": 0.28},
                    "touchline_distance": {"scale": 9.7},
                },
            },
            {
                "group": "team_centroids",
                "weight": 1.0,
                "features": {
                    "att_centroid_x": {"scale": 17.0},
                    "att_centroid_y": {"scale": 8.4},
                    "def_centroid_x": {"scale": 17.0},
                    "def_centroid_y": {"scale": 8.5},
                },
            },
            {
                "group": "team_compactness",
                "weight": 1.0,
                "features": {"att_compactness": {"scale": 2.9}, "def_compactness": {"scale": 2.4}},
            },
            {
                "group": "team_extent",
                "weight": 1.0,
                "features": {
                    "att_width": {"scale": 9.2},
                    "def_width": {"scale": 6.0},
                    "att_depth": {"scale": 6.3},
                    "def_depth": {"scale": 7.6},
                },
            },
            {
                "group": "defensive_line",
                "weight": 1.0,
                "features": {"def_deepest_outfield_x": {"scale": 14.0}},
            },
            {
                "group": "attacking_line",
                "weight": 1.0,
                "features": {"att_most_advanced_x": {"scale": 15.0}},
            },
            {
                "group": "team_motion",
                "weight": 1.0,
                "features": {
                    "att_centroid_velocity_x": {"scale": 1.7},
                    "att_centroid_velocity_y": {"scale": 1.2},
                    "def_centroid_velocity_x": {"scale": 1.9},
                    "def_centroid_velocity_y": {"scale": 1.4},
                },
            },
            {
                "group": "around_ball_context",
                "weight": 1.0,
                "features": {
                    "nearest_defender_distance": {"scale": 5.6},
                    "nearest_attacker_distance": {"scale": 4.1},
                    "defenders_within_5m": {"scale": 0.72},
                    "defenders_within_10m": {"scale": 1.4},
                    "attackers_within_10m": {"scale": 0.98},
                    "defenders_goal_side": {"scale": 2.8},
                    "attackers_ahead_of_ball": {"scale": 3.0},
                    "defenders_in_shooting_cone": {"scale": 0.82},
                },
            },
            {
                "group": "defensive_pressure",
                "weight": 1.0,
                "features": {"pressure": {"scale": 5.1, "fill": 7.5}},
            },
            {
                "group": "offensive_support",
                "weight": 1.0,
                "features": {
                    "support_nearest": {"scale": 4.3, "fill": 10.0},
                    "support_mean3": {"scale": 4.3, "fill": 14.0},
                },
            },
            {
                "group": "closing_speed",
                "weight": 1.0,
                "features": {"closing_speed": {"scale": 1.9, "fill": 1.1}},
            },
            {
                "group": "carrier_status",
                "weight": 1.0,
                "features": {"carrier_assigned": {"scale": 0.48}},
            },
        ],
    },
}
NAMED_SPECS: dict[str, DistanceSpec] = {
    name: spec_from_mapping(config) for name, config in NAMED_CONFIGS.items()
}


def named_distance(
    name: str,
    possessing_teams: Mapping[SituationKey, str] | None = None,
    *,
    cache: bool = False,
    last_frames: int | None = None,
) -> ComposedDistance:
    """The named distance `name` (``NAMED_SPECS``), as ``distance_from_spec`` makes it."""

    if name not in NAMED_SPECS:
        raise ValueError(f"unknown distance {name!r}; choose from {list(NAMED_SPECS)}")
    return distance_from_spec(
        NAMED_SPECS[name], possessing_teams, cache=cache, last_frames=last_frames
    )
