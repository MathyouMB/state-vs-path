"""The physical ranges features are divided by (``docs/methods/features.md``, "Scales")."""

import numpy as np

from soccer_situation_domain import PITCH_LENGTH_M, PITCH_WIDTH_M

HALF_DIAGONAL_M = float(np.hypot(PITCH_LENGTH_M, PITCH_WIDTH_M) / 2)
PRESSING_RANGE_M = 10.0
SHORT_PASS_M = 20.0
PLAYER_SPRINT_MS = 10.0
FIRM_PASS_MS = 20.0
PLAYERS_PER_TEAM = 11
PLAYERS_ON_PITCH = 2 * PLAYERS_PER_TEAM
GOAL_ANGLE_RANGE_RAD = np.pi / 2
SHARE = 1.0
