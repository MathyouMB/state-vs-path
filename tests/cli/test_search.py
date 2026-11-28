import argparse
import json
from pathlib import Path

import pytest

from cli import search as cli_search
from cli.main import build_parser, main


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
