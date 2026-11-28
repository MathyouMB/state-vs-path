import argparse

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
