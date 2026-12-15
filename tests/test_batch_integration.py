"""Phase 7 integration tests for the batch Lanczos queue."""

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


def test_batch_encodes_two_synthetic_files_and_reports_corrupt_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner, ffmpeg, ffprobe = _tools()
    input_directory = tmp_path / "input"
    output_directory = tmp_path / "output"
    input_directory.mkdir()

    for name in ("episode01.mkv", "episode02.mkv"):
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
                "testsrc=size=160x120:rate=10:duration=1",
                "-c:v",
                "ffv1",
                str(input_directory / name),
            ),
        )
    (input_directory / "corrupt.mkv").write_bytes(b"not a media file")

    code = cli.main(
        [
            "batch",
            str(input_directory),
            "--out",
            str(output_directory),
            "--engine",
            "lanczos",
            "--target",
            "120",
            "--pattern",
            "*.mkv",
        ]
    )
    captured = capsys.readouterr()

    assert code == 1
    assert "Succeeded: 2" in captured.out
    assert "Failed: 1" in captured.out
    assert "corrupt.mkv" in captured.out
    assert (output_directory / "episode01.mkv").exists()
    assert (output_directory / "episode02.mkv").exists()
    assert "FAILED" in (output_directory / "batch.log").read_text(encoding="utf-8")

    reader = FFprobeAdapter(runner, ffprobe)
    for name in ("episode01.mkv", "episode02.mkv"):
        info = reader.read(output_directory / name)
        assert (info.width, info.height) == (160, 120)
