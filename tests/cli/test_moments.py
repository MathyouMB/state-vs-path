import argparse
from pathlib import Path

import pytest

from cli import moments as cli_moments


@pytest.mark.parametrize(
    ("text", "row"), [("0:12", 300), ("1:02.5", 1562), ("12", 300), ("90", 2250)]
)
def test_times_become_rows(text: str, row: int) -> None:
    parsed = cli_moments.clock_row(text)

    assert parsed == row


@pytest.mark.parametrize("text", ["abc", "1:xx", "-3"])
def test_bad_times_are_rejected(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli_moments.clock_row(text)


def test_the_moment_is_described_as_search_and_figure_print_it() -> None:
    args = argparse.Namespace(match="G1", period=2, at=1562)

    described = cli_moments.describe_moment("metrica", args)

    assert described == "metrica/G1 · period 2 · 01:02.5"


def test_the_named_match_is_found_and_loaded(corpus_dir: Path) -> None:
    args = argparse.Namespace(corpus=corpus_dir, match="G1", dataset=None, period=1)

    prepared, match = cli_moments.load_moment_match(args)

    assert (prepared.dataset, match.match_id) == ("metrica", "G1")


def test_a_period_the_match_does_not_have_is_rejected(corpus_dir: Path) -> None:
    args = argparse.Namespace(corpus=corpus_dir, match="G1", dataset=None, period=3)

    with pytest.raises(SystemExit, match=r"has periods \[1\], not 3"):
        cli_moments.load_moment_match(args)
