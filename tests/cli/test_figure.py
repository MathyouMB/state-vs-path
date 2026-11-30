from pathlib import Path

import pytest

from cli import figure as cli_figure
from cli.main import build_parser, main

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_defaults() -> None:
    args = build_parser().parse_args(["figure", "--match", "G0", "--at", "0:11"])

    assert (args.period, args.at, args.out) == (1, 275, None)
    assert args.methods == ["ball", "multi_agent", "interaction", "end_state"]
    assert not args.include_own_match


def test_the_default_output_is_named_after_the_moment() -> None:
    output = cli_figure.default_output("G1", 2, 275)

    assert output == cli_figure.DEFAULT_FIGURES_DIR / "G1_P2_00m11.0s.png"


def test_draws_the_query_and_three_precedents_per_distance(
    corpus_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "moment.png"
    argv = ["figure", "--corpus", str(corpus_dir), "--match", "G1", "--at", "0:11"]

    exit_code = main([*argv, "--out", str(output)])
    printed = capsys.readouterr().out
    rows = [line for line in printed.splitlines() if line.split(":")[0] in cli_figure.SCORE_FORMATS]

    assert exit_code == 0
    assert output.read_bytes()[: len(PNG_SIGNATURE)] == PNG_SIGNATURE
    assert len(rows) == len(cli_figure.SCORE_FORMATS)
    for row in rows:
        precedents = row.split(": ")[1].split(", ")
        assert len(precedents) == 3
        assert not any(precedent.startswith("G1-") for precedent in precedents)
    assert f"saved {output}" in printed


def test_the_precedents_are_those_search_finds(
    corpus_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    moment = ["--corpus", str(corpus_dir), "--match", "G2", "--at", "0:16", "--methods", "ball"]
    main(["search", *moment, "--k", "3", "--json"])
    searched = capsys.readouterr().out

    main(["figure", *moment, "--out", str(tmp_path / "ball.png")])
    [row] = [line for line in capsys.readouterr().out.splitlines() if line.startswith("ball:")]

    assert all(f'"id": "{situation}"' in searched for situation in row[len("ball: ") :].split(", "))


def test_nothing_to_draw_says_so(
    corpus_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "none.png"
    argv = ["figure", "--corpus", str(corpus_dir), "--match", "G0", "--at", "0:08.85"]

    exit_code = main([*argv, "--out", str(output)])

    assert exit_code == 1
    assert "waiting for 1 s" in capsys.readouterr().out
    assert not output.exists()


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--match", "nope", "--at", "1"], "no prepared match"),
        (["--match", "G0", "--period", "3", "--at", "1"], "not 3"),
        (["--match", "G0"], "give --at"),
    ],
)
def test_bad_moments_are_rejected(corpus_dir: Path, argv: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        main(["figure", "--corpus", str(corpus_dir), *argv])
