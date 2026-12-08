import numpy as np

from soccer_situation_domain import FRAME_SECONDS, TrackingSequence, mirrored


def test_mirror_flips_y_and_twice_is_the_identity() -> None:
    rng = np.random.default_rng(0)
    players = rng.uniform(-30, 30, (2, 25, 12, 2))
    players[:, :, -1] = np.nan  # one unused slot
    tracking = TrackingSequence(
        timestamps=np.arange(25) * FRAME_SECONDS,
        ball=rng.uniform(-30, 30, (25, 2)),
        home_players=players[0],
        away_players=players[1],
    )

    reflected = mirrored(tracking)
    twice = mirrored(reflected)

    np.testing.assert_array_equal(reflected.ball[:, 0], tracking.ball[:, 0])
    np.testing.assert_array_equal(reflected.ball[:, 1], -tracking.ball[:, 1])
    np.testing.assert_array_equal(twice.home_players, tracking.home_players)
    np.testing.assert_array_equal(reflected.timestamps, tracking.timestamps)
