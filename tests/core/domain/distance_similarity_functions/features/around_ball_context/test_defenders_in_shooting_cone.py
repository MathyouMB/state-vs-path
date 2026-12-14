import numpy as np

from distance_similarity_functions.features.around_ball_context.defenders_in_shooting_cone import (
    in_shooting_cone,
)


def test_shooting_cone_is_the_angle_between_the_posts() -> None:
    ball = np.array([[42.5, 0.0]])  # 10 m out, centrally
    players = np.array([[[47.5, 0.0], [47.5, 1.8], [47.5, 2.0], [37.5, 0.0], [47.5, -1.8]]])

    inside = in_shooting_cone(players, ball)

    np.testing.assert_array_equal(inside, [[True, True, False, False, True]])
