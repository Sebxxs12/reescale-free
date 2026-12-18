"""FFmpeg integration tests for the frame-based AI pipeline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.upscale import upscale_realesrgan
from reescale_free.domain.models import JobSettings, StreamKind

pytestmark = pytest.mark.integration


class _CopyEngine:
    name = "copy-test-frames"

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        return ("copy-frames", str(src), str(dst))

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        for frame in src.glob(f"frame_*.{settings.frame_format}"):
            shutil.copyfile(frame, dst / frame.name)


def _tools() -> tuple[SubprocessRunner, str, str]:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    ffprobe = locator.which("ffprobe")
    assert ffmpeg is not None and ffprobe is not None
    return SubprocessRunner(), ffmpeg, ffprobe


def _run(runner: SubprocessRunner, args: tuple[str, ...]) -> str:
    result = runner.run(args, timeout=60)
    assert result.ok, result.stderr
    return result.stdout


def test_frame_pipeline_preserves_rate_audio_subtitles_and_metadata(
    tmp_path: Path,
) -> None:
    runner, ffmpeg, ffprobe = _tools()
    source = tmp_path / "source.mkv"
    output = tmp_path / "output.mkv"
    subtitles = tmp_path / "captions.srt"
    subtitles.write_text(
        "1\n00:00:00,200 --> 00:00:00,800\nSynthetic caption\n",
        encoding="utf-8",
    )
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
            "testsrc=size=80x60:rate=10:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1",
            "-i",
            str(subtitles),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:s:0",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            "-c:s",
            "srt",
            "-metadata",
            "title=Phase 5 integration source",
            str(source),
        ),
    )

    upscale_realesrgan(
        source,
        output,
        JobSettings(target_height=120, engine="realesrgan", scale=2),
        reader=FFprobeAdapter(runner, ffprobe),
        scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
        command_builder=FFmpegCommandBuilder(ffmpeg),
        engine=_CopyEngine(),
        runner=runner,
    )

    info = FFprobeAdapter(runner, ffprobe).read(output)
    assert (info.width, info.height) == (160, 120)
    assert info.fps == pytest.approx(10)
    assert info.duration_s == pytest.approx(1, abs=0.1)
    assert sum(stream.kind is StreamKind.AUDIO for stream in info.streams) == 1
    assert sum(stream.kind is StreamKind.SUBTITLE for stream in info.streams) == 1
    count = _run(
        runner,
        (
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output),
        ),
    )
    assert int(count.strip()) == 10
    metadata = _run(
        runner,
        (
            ffprobe,
            "-v",
            "error",
            "-show_format",
            "-print_format",
            "json",
            str(output),
        ),
    )
    assert json.loads(metadata)["format"]["tags"]["title"] == "Phase 5 integration source"

    # Also verify multi-chunk streaming encode + lossless concat preserves exact frame count
    chunked_output = tmp_path / "chunked.mkv"
    upscale_realesrgan(
        source,
        chunked_output,
        JobSettings(
            target_height=120,
            engine="realesrgan",
            scale=2,
            codec="libx264",
            crf=28,
            deinterlace="off",
            chunk_size=5,
        ),
        reader=FFprobeAdapter(runner, ffprobe),
        scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
        command_builder=FFmpegCommandBuilder(ffmpeg),
        engine=_CopyEngine(),
        runner=runner,
    )
    chunked_count = _run(
        runner,
        (
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(chunked_output),
        ),
    )
    assert int(chunked_count.strip()) == 10
    chunked_info = FFprobeAdapter(runner, ffprobe).read(chunked_output)
    assert sum(stream.kind is StreamKind.AUDIO for stream in chunked_info.streams) == 1
    assert sum(stream.kind is StreamKind.SUBTITLE for stream in chunked_info.streams) == 1
