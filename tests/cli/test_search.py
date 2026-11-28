import argparse
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from cli import search as cli_search
from cli.main import build_parser, main
from dataset_loaders.prepared import write_match
from soccer_situation_domain.match import AWAY, HOME, EventType, Match, MatchEvent
from soccer_situation_domain.tracking import FRAME_SECONDS, TrackingSequence

POSSESSION = 220
PERIOD = 8 * POSSESSION


def team(rng: np.random.Generator, keeper_x: float) -> NDArray[np.float64]:
    outfield = rng.uniform(-30, 30, (10, 2)) + np.cumsum(
        rng.normal(0, 0.2, (PERIOD, 10, 2)), axis=0
    )
    return np.concatenate([np.tile([keeper_x, 0.0], (PERIOD, 1, 1)), outfield], axis=1)


def synthetic_match(match_id: str, seed: int) -> Match:
    """Alternating 8.8 s possessions with the ball beside one possessing player."""

    rng = np.random.default_rng(seed)
    home, away = team(rng, -50.0), team(rng, 50.0)
    ball = np.empty((PERIOD, 2))
    events = []
    for i in range(PERIOD // POSSESSION):
        side = HOME if i % 2 == 0 else AWAY
        players = home if side == HOME else away
        start = i * POSSESSION
        ball[start : start + POSSESSION] = players[start : start + POSSESSION, 1 + i % 10] + 0.5
        opening = EventType.SET_PIECE if i == 0 else EventType.RECOVERY
        events.append(MatchEvent(side, opening, 1, start, None))
        events.append(MatchEvent(side, EventType.PASS, 1, start + 60, start + 80))
        ending = [EventType.BALL_LOST, EventType.SHOT][i % 2]
        events.append(MatchEvent(side, ending, 1, start + POSSESSION - 10, start + POSSESSION - 5))
    tracking = TrackingSequence(
        np.arange(PERIOD, dtype=np.float64) * FRAME_SECONDS, ball, home, away
    )
    return Match(match_id, {1: tracking}, {1: np.arange(PERIOD, dtype=np.int64)}, tuple(events))


@pytest.fixture(scope="module")
def corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("corpus")
    for i in range(3):
        write_match(synthetic_match(f"G{i}", seed=i), "metrica", path)
    return path


@pytest.mark.parametrize(
    ("text", "row"), [("0:12", 300), ("1:02.5", 1562), ("12", 300), ("90", 2250)]
)
def test_times_become_rows(text: str, row: int) -> None:
    parsed = cli_search.clock_row(text)

    assert parsed == row


@pytest.mark.parametrize("text", ["abc", "1:xx", "-3"])
def test_bad_times_are_rejected(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli_search.clock_row(text)


def test_defaults() -> None:
    args = build_parser().parse_args(["search", "--match", "G0"])

    assert (args.period, args.at, args.k) == (1, None, 20)
    assert args.methods == ["ball", "multi_agent", "interaction"]
    assert not args.include_own_match and not args.json


def test_lists_possessions(corpus_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["search", "--corpus", str(corpus_dir), "--match", "G1", "--possessions"])
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "8 possessions in period 1" in out and "set piece -> ball lost" in out


def test_prints_precedents_and_forecasts(
    corpus_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["search", "--corpus", str(corpus_dir), "--match", "G1", "--at", "0:11", "--k", "3"]

    exit_code = main(argv)
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines() if line.strip()[:1].isdigit()]
    precedents = [row[1] for row in rows if row[1].startswith("metrica/")]

    assert exit_code == 0
    assert "Away in possession since 00:08.8: searching with its first 2.2 s of 5 s" in out
    for method in ("ball:", "multi_agent:", "interaction:"):
        assert method in out
    assert "next_action" in out and "metrica/G" in out
    assert len(precedents) == 9  # 3 per distance
    assert "metrica/G1" not in precedents  # never the query's own match
    assert "what happened" in out


def test_json_is_the_live_browsers_answer(
    corpus_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["search", "--corpus", str(corpus_dir), "--match", "G2", "--at", "0:16", "--json"]
    argv += ["--methods", "ball", "--k", "2", "--include-own-match"]

    exit_code = main(argv)
    payload = json.loads(capsys.readouterr().out)
    [result] = payload["results"]

    assert exit_code == 0
    assert payload["query"]["complete"] and payload["query"]["frames"] == 125
    assert result["method"] == "ball" and len(result["precedents"]) == 2
    assert result["precedents"][0]["match_id"] == "G2"  # its own situation, distance 0
    assert result["precedents"][0]["distance"] == 0.0


def test_nothing_to_search_says_so(corpus_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["search", "--corpus", str(corpus_dir), "--match", "G0", "--at", "0:08.85"])

    assert exit_code == 1
    assert "waiting for 1 s" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--match", "nope", "--at", "1"], "no prepared match"),
        (["--match", "G0", "--period", "3", "--at", "1"], "not 3"),
        (["--match", "G0"], "give --at"),
    ],
)
def test_bad_matches_are_rejected(corpus_dir: Path, argv: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        main(["search", "--corpus", str(corpus_dir), *argv])
