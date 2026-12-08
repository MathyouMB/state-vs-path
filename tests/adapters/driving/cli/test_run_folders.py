import argparse
from pathlib import Path

from cli.run_folders import command_line, output_folder


def test_output_dir_is_created_and_used_as_given(tmp_path: Path) -> None:
    exact = tmp_path / "exact" / "folder"
    args = argparse.Namespace(output_dir=exact, runs_dir=tmp_path / "runs", name=None)

    folder = output_folder(args)

    assert folder == exact
    assert exact.is_dir()
    assert not (tmp_path / "runs").exists()


def test_without_output_dir_a_new_named_folder_goes_under_runs_dir(tmp_path: Path) -> None:
    args = argparse.Namespace(output_dir=None, runs_dir=tmp_path, name="trial")

    folder = output_folder(args)

    assert folder.parent == tmp_path
    assert folder.name.endswith("_trial")
    assert folder.is_dir()


def test_command_line_is_the_typed_command() -> None:
    typed = argparse.Namespace(argv=["evaluate", "--name", "two words"])

    line = command_line(typed, "evaluate")

    assert line == "stratalign evaluate --name 'two words'"


def test_command_line_without_a_typed_command_is_the_subcommand() -> None:
    untyped = argparse.Namespace()

    line = command_line(untyped, "benchmark")

    assert line == "stratalign benchmark"
