from pathlib import Path

import numpy as np

from evaluation import ConfigScores, TargetScores
from run_records import ScoreCache, read_json, read_rows, write_json, write_rows


def scores() -> ConfigScores:
    keys = (("match-1", "a"), ("match-2", "b"))
    target = TargetScores(
        keys,
        np.array([0.1, 0.2]),
        np.array([0.3, 0.4]),
        np.array([0.5, 0.5]),
        np.array([0.7, 0.7]),
    )
    return ConfigScores({"next_action": target, "final_third": target}, ranking_seconds=1.5)


def test_cached_scores_come_back_as_they_were_saved(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path / "cache")
    saved = scores()

    cache.save("last_frame_abc", saved)
    loaded = cache.load("last_frame_abc")

    assert loaded is not None
    assert list(loaded.by_target) == ["next_action", "final_third"]
    assert loaded.by_target["next_action"].keys == saved.by_target["next_action"].keys
    np.testing.assert_array_equal(loaded.by_target["final_third"].log_loss, [0.3, 0.4])
    assert loaded.ranking_seconds == 1.5


def test_a_config_never_scored_is_not_in_the_cache(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path)

    missing = cache.load("trajectory_def")
    unsupported = cache.load_unsupported("trajectory_def")

    assert missing is None and unsupported is None


def test_an_unsupported_config_keeps_its_reason(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path)

    cache.save_unsupported("last_frame_xyz", "no defined group", 1922)
    record = cache.load_unsupported("last_frame_xyz")

    assert record == {"reason": "no defined group", "undefined_situations": 1922}
    assert cache.load("last_frame_xyz") is None


def test_rows_and_json_round_trip(tmp_path: Path) -> None:
    rows = [{"target": "next_action", "brier": 0.4}, {"target": "final_third", "brier": 0.3}]

    write_rows(tmp_path / "rows.csv", rows)
    write_json(tmp_path / "record.json", {"selected": ["ball_position"]})

    assert read_rows(tmp_path / "rows.csv") == [
        {"target": "next_action", "brier": "0.4"},
        {"target": "final_third", "brier": "0.3"},
    ]
    assert read_json(tmp_path / "record.json") == {"selected": ["ball_position"]}
