"""The features distances are composed of, one per file, in the groups distances compare
together: ``features/{group}/{feature}.py``."""

from .around_ball_context import AROUND_BALL_CONTEXT
from .attacking_line import ATTACKING_LINE
from .ball_motion import BALL_MOTION
from .ball_motion_over_1s import BALL_MOTION_OVER_1S
from .ball_peak_speed import BALL_PEAK_SPEED
from .ball_position import BALL_POSITION
from .ball_progress import BALL_PROGRESS
from .ball_start import BALL_START
from .base import Feature, FeatureGroup, feature_columns, group_features
from .box_presence import BOX_PRESENCE
from .byline import BYLINE
from .carrier_motion import CARRIER_MOTION
from .carrier_status import CARRIER_STATUS
from .closing_speed import CLOSING_SPEED
from .defensive_line import DEFENSIVE_LINE
from .defensive_pressure import DEFENSIVE_PRESSURE
from .frames import (
    DEFAULT_MAX_CARRIER_DISTANCE_M,
    DEFAULT_VELOCITY_LAG_FRAMES,
    MIN_PLAYERS_PER_TEAM,
    ONE_SECOND_FRAMES,
    Frames,
    MissingPlayerObservationError,
    backward_velocity,
    check_carrier_settings,
    control_cells,
    observed_players,
    observed_teams,
    validated_frames,
)
from .nearest_defender_position import NEAREST_DEFENDER_POSITION
from .nearest_defenders import NEAREST_DEFENDERS
from .offensive_support import OFFENSIVE_SUPPORT
from .offside_line import OFFSIDE_LINE
from .passing_lanes import PASSING_LANES
from .pitch_context import PITCH_CONTEXT
from .player_speed import PLAYER_SPEED
from .relative_lines import RELATIVE_LINES
from .space_control import SPACE_CONTROL
from .team_centroids import TEAM_CENTROIDS
from .team_compactness import TEAM_COMPACTNESS
from .team_extent import TEAM_EXTENT
from .team_motion import TEAM_MOTION
from .team_motion_over_1s import TEAM_MOTION_OVER_1S

# Every feature group, by name.
FEATURE_GROUPS: dict[str, FeatureGroup] = {
    group.name: group
    for group in (
        AROUND_BALL_CONTEXT,
        ATTACKING_LINE,
        BALL_MOTION,
        BALL_MOTION_OVER_1S,
        BALL_PEAK_SPEED,
        BALL_POSITION,
        BALL_PROGRESS,
        BALL_START,
        BOX_PRESENCE,
        BYLINE,
        CARRIER_MOTION,
        CARRIER_STATUS,
        CLOSING_SPEED,
        DEFENSIVE_LINE,
        DEFENSIVE_PRESSURE,
        NEAREST_DEFENDER_POSITION,
        NEAREST_DEFENDERS,
        OFFENSIVE_SUPPORT,
        OFFSIDE_LINE,
        PASSING_LANES,
        PITCH_CONTEXT,
        PLAYER_SPEED,
        RELATIVE_LINES,
        SPACE_CONTROL,
        TEAM_CENTROIDS,
        TEAM_COMPACTNESS,
        TEAM_EXTENT,
        TEAM_MOTION,
        TEAM_MOTION_OVER_1S,
    )
}

__all__ = [
    "AROUND_BALL_CONTEXT",
    "ATTACKING_LINE",
    "BALL_MOTION",
    "BALL_MOTION_OVER_1S",
    "BALL_PEAK_SPEED",
    "BALL_POSITION",
    "BALL_PROGRESS",
    "BALL_START",
    "BOX_PRESENCE",
    "BYLINE",
    "CARRIER_MOTION",
    "CARRIER_STATUS",
    "CLOSING_SPEED",
    "DEFAULT_MAX_CARRIER_DISTANCE_M",
    "DEFAULT_VELOCITY_LAG_FRAMES",
    "DEFENSIVE_LINE",
    "DEFENSIVE_PRESSURE",
    "FEATURE_GROUPS",
    "MIN_PLAYERS_PER_TEAM",
    "NEAREST_DEFENDERS",
    "NEAREST_DEFENDER_POSITION",
    "OFFENSIVE_SUPPORT",
    "OFFSIDE_LINE",
    "ONE_SECOND_FRAMES",
    "PASSING_LANES",
    "PITCH_CONTEXT",
    "PLAYER_SPEED",
    "RELATIVE_LINES",
    "SPACE_CONTROL",
    "TEAM_CENTROIDS",
    "TEAM_COMPACTNESS",
    "TEAM_EXTENT",
    "TEAM_MOTION",
    "TEAM_MOTION_OVER_1S",
    "Feature",
    "FeatureGroup",
    "Frames",
    "MissingPlayerObservationError",
    "backward_velocity",
    "check_carrier_settings",
    "control_cells",
    "feature_columns",
    "group_features",
    "observed_players",
    "observed_teams",
    "validated_frames",
]
