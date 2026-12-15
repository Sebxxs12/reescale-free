"""Phase 0 acceptance tests: package metadata and CLI skeleton."""

import subprocess
import sys

import pytest

from reescale_free import __version__
from reescale_free.cli import IMPLEMENTED, SUBCOMMANDS, main

pytestmark = pytest.mark.unit


def test_version_flag_prints_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_help_lists_all_planned_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in SUBCOMMANDS:
        assert name in out


def test_no_command_prints_help_and_succeeds(capsys):
    assert main([]) == 0
    assert "usage:" in capsys.readouterr().out


def test_unknown_subcommand_exits_nonzero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["frobnicate"])
    assert exc.value.code != 0


@pytest.mark.parametrize("name", [n for n in SUBCOMMANDS if n not in IMPLEMENTED])
def test_unimplemented_subcommands_report_phase(name, capsys):
    assert main([name]) == 2
    err = capsys.readouterr().err
    assert "not implemented yet" in err
    assert f"Phase {SUBCOMMANDS[name][1]}" in err


def test_module_entry_point_runs():
    result = subprocess.run(
        [sys.executable, "-m", "reescale_free.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert __version__ in result.stdout
