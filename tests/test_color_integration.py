"""FFmpeg/ffprobe integration test verifying BT.709 colour tags on output (Q8)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.upscale import upscale_lanczos
from reescale_free.domain.models import JobSettings

pytestmark = pytest.mark.integration


def test_untagged_sd_output_is_tagged_bt709_when_read_back_with_ffprobe(tmp_path: Path) -> None:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    ffprobe = locator.which("ffprobe")
    assert ffmpeg is not None and ffprobe is not None

    source = tmp_path / "untagged360.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=12:duration=0.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )

    runner = SubprocessRunner()
    reader = FFprobeAdapter(runner, ffprobe)
    output = tmp_path / "out709.mkv"
    upscale_lanczos(
        source,
        output,
        JobSettings(
            target_height=360,
            engine="lanczos",
            codec="libx264",
            crf=28,
            deinterlace="off",
            color_matrix="auto",
        ),
        reader=reader,
        scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
        command_builder=FFmpegCommandBuilder(ffmpeg),
        runner=runner,
        force=True,
    )
    info = reader.read(output)
    assert info.color_space == "bt709"
    assert info.color_primaries == "bt709"
    assert info.color_transfer == "bt709"
