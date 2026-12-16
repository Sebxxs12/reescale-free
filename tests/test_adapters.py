"""Phase 1: the real runner and tool locator (no FFmpeg needed)."""

import os
import stat
import sys
from pathlib import Path

import pytest

from reescale_free.adapters.runner import (
    EXIT_NOT_EXECUTABLE,
    EXIT_NOT_FOUND,
    EXIT_TIMEOUT,
    SubprocessRunner,
)
from reescale_free.adapters.tools import PathToolLocator

pytestmark = pytest.mark.unit

POSIX_ONLY = pytest.mark.skipif(sys.platform.startswith("win"), reason="needs POSIX exec bits")


def make_executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


# --- SubprocessRunner -------------------------------------------------------


def test_runner_captures_stdout_and_exit_code() -> None:
    result = SubprocessRunner().run([sys.executable, "-c", "print('hi')"])
    assert result.ok
    assert result.stdout.strip() == "hi"
    assert result.args[0] == sys.executable


def test_runner_reports_nonzero_exit_and_stderr() -> None:
    code = "import sys; sys.stderr.write('bad'); sys.exit(3)"
    result = SubprocessRunner().run([sys.executable, "-c", code])
    assert not result.ok
    assert result.returncode == 3
    assert "bad" in result.stderr


def test_runner_missing_binary_returns_not_found_instead_of_raising() -> None:
    result = SubprocessRunner().run(["definitely-not-a-real-binary-xyz"])
    assert result.returncode == EXIT_NOT_FOUND
    assert result.stderr


def test_runner_timeout_returns_timeout_code() -> None:
    result = SubprocessRunner().run(
        [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.3
    )
    assert result.returncode == EXIT_TIMEOUT


@POSIX_ONLY
def test_runner_non_executable_file_returns_not_executable(tmp_path: Path) -> None:
    script = tmp_path / "script"
    script.write_text("echo hi")
    script.chmod(0o644)
    assert SubprocessRunner().run([str(script)]).returncode == EXIT_NOT_EXECUTABLE


def test_runner_does_not_use_a_shell() -> None:
    result = SubprocessRunner().run([sys.executable, "-c", "print('a;b')", ";", "echo", "x"])
    # The extra tokens are plain arguments to python, not shell syntax.
    assert result.stdout.strip() == "a;b"


# --- PathToolLocator --------------------------------------------------------


@POSIX_ONLY
def test_locator_finds_tool_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool = make_executable(tmp_path / "faketool")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert PathToolLocator().which("faketool") == str(tool)


def test_locator_returns_none_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert PathToolLocator().which("faketool") is None


@pytest.mark.parametrize("name", ["ffmpeg", "ffprobe"])
def test_locator_finds_winget_ffmpeg(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Patch the locator's own OS check, never sys.platform: shutil.which reads that too and
    # on Python 3.12+ would try to call Windows-only APIs on Linux.
    monkeypatch.setattr("reescale_free.adapters.tools._is_windows", lambda: True)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    binary = (
        tmp_path
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "Gyan.FFmpeg_test"
        / "ffmpeg-9.1-full_build"
        / "bin"
        / f"{name}.exe"
    )
    binary.parent.mkdir(parents=True)
    binary.touch()

    assert PathToolLocator().which(name) == str(binary)


@POSIX_ONLY
def test_locator_ignores_non_executable_file_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "faketool").write_text("data")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert PathToolLocator().which("faketool") is None


@POSIX_ONLY
def test_locator_accepts_explicit_path(tmp_path: Path) -> None:
    tool = make_executable(tmp_path / "rs")
    assert PathToolLocator().which(str(tool)) == str(tool)


def test_locator_explicit_missing_path_is_none(tmp_path: Path) -> None:
    assert PathToolLocator().which(str(tmp_path / "nope")) is None


def test_locator_explicit_directory_is_none(tmp_path: Path) -> None:
    assert PathToolLocator().which(str(tmp_path)) is None


def test_locator_finds_the_running_python() -> None:
    found = PathToolLocator().which(sys.executable)
    assert found is not None
    assert os.path.samefile(found, sys.executable)
