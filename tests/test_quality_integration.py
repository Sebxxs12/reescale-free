"""FFmpeg integration tests for preview and side-by-side comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from reescale_free import cli
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator

pytestmark = pytest.mark.integration


def _tools() -> tuple[SubprocessRunner, str, str]:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    ffprobe = locator.which("ffprobe")
    assert ffmpeg is not None and ffprobe is not None
    return SubprocessRunner(), ffmpeg, ffprobe


def _run(runner: SubprocessRunner, args: tuple[str, ...]) -> None:
    result = runner.run(args, timeout=60)
    assert result.ok, result.stderr


def test_preview_of_five_seconds_is_created(tmp_path: Path) -> None:
    runner, ffmpeg, ffprobe = _tools()
    source = tmp_path / "source.mkv"
    preview = tmp_path / "preview.mkv"
    _run(
        runner,
        (
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=10:duration=8",
            "-c:v",
            "ffv1",
            str(source),
        ),
    )

    assert (
        cli.main(
            [
                "upscale",
                str(source),
                "-o",
                str(preview),
                "--engine",
                "lanczos",
                "--target",
                "120",
                "--preview-start",
                "1",
                "--preview-seconds",
                "5",
            ]
        )
        == 0
    )

    info = FFprobeAdapter(runner, ffprobe).read(preview)
    assert info.duration_s == pytest.approx(5, abs=0.2)


def test_compare_creates_side_by_side_output(tmp_path: Path) -> None:
    runner, ffmpeg, ffprobe = _tools()
    first = tmp_path / "first.mkv"
    second = tmp_path / "second.mkv"
    comparison = tmp_path / "comparison.mkv"
    for path in (first, second):
        _run(
            runner,
            (
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=10:duration=6",
                "-c:v",
                "ffv1",
                str(path),
            ),
        )

    assert (
        cli.main(
            [
                "compare",
                str(first),
                str(second),
                "-o",
                str(comparison),
                "--timestamp",
                "1",
                "--duration",
                "5",
            ]
        )
        == 0
    )

    info = FFprobeAdapter(runner, ffprobe).read(comparison)
    assert info.width == 1280
    assert info.duration_s == pytest.approx(5, abs=0.2)
