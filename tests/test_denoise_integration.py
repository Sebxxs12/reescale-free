"""FFmpeg integration tests verifying denoise and deband filter chains execute cleanly (Q5)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder, detect_ffmpeg_filters
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.upscale import upscale_lanczos
from reescale_free.domain.models import JobSettings

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("level", ["light", "medium", "strong"])
def test_denoise_and_deband_filter_chains_run_in_ffmpeg(tmp_path: Path, level: str) -> None:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    ffprobe = locator.which("ffprobe")
    assert ffmpeg is not None and ffprobe is not None

    source = tmp_path / "src.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=12:duration=0.5",
            "-c:v",
            "libx264",
            "-b:v",
            "120k",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )

    runner = SubprocessRunner()
    available = detect_ffmpeg_filters(runner, ffmpeg)
    output = tmp_path / f"out_{level}.mkv"
    upscale_lanczos(
        source,
        output,
        JobSettings(
            target_height=180,
            engine="lanczos",
            codec="libx264",
            crf=28,
            deinterlace="off",
            denoise=level,
            deband=True,
        ),
        reader=FFprobeAdapter(runner, ffprobe),
        scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
        command_builder=FFmpegCommandBuilder(ffmpeg, available_filters=available),
        runner=runner,
        force=True,
    )
    assert output.is_file()
    info = FFprobeAdapter(runner, ffprobe).read(output)
    assert info.height == 180
