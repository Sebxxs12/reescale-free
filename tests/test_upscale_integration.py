"""Phase 3 acceptance tests using generated media and real FFmpeg binaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reescale_free import cli
from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.upscale import upscale_lanczos
from reescale_free.domain.models import JobSettings, MediaInfo, StreamKind

pytestmark = pytest.mark.integration


def _tools() -> tuple[SubprocessRunner, str, str]:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    ffprobe = locator.which("ffprobe")
    assert ffmpeg is not None and ffprobe is not None
    return SubprocessRunner(), ffmpeg, ffprobe


def _run(args: tuple[str, ...]) -> None:
    result = SubprocessRunner().run(args, timeout=60)
    assert result.ok, result.stderr


def _upscale(
    input_path: Path,
    output_path: Path,
    *,
    target_height: int,
) -> tuple[SubprocessRunner, str]:
    runner, ffmpeg, ffprobe = _tools()
    upscale_lanczos(
        input_path,
        output_path,
        JobSettings(
            target_height=target_height,
            engine="lanczos",
            codec="libx265",
            crf=30,
        ),
        reader=FFprobeAdapter(runner, ffprobe),
        scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
        command_builder=FFmpegCommandBuilder(ffmpeg),
        runner=runner,
    )
    return runner, ffprobe


def _read_info(path: Path, ffprobe: str) -> MediaInfo:
    return FFprobeAdapter(SubprocessRunner(), ffprobe).read(path)


def test_480p_clip_encodes_to_1080p_with_audio_and_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner, ffmpeg, ffprobe = _tools()
    input_path = tmp_path / "480p input.mkv"
    output_path = tmp_path / "1080p output.mkv"
    _run(
        (
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=720x480:rate=24:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:sample_rate=48000:duration=1",
            "-vf",
            "setsar=8/9",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            "-metadata",
            "title=phase3 synthetic source",
            str(input_path),
        )
    )

    assert (
        cli.main(
            [
                "upscale",
                str(input_path),
                "-o",
                str(output_path),
                "--engine",
                "lanczos",
            ]
        )
        == 0
    )
    assert f"Created {output_path}" in capsys.readouterr().out

    info = _read_info(output_path, ffprobe)
    assert (info.width, info.height) == (1440, 1080)
    assert info.sar == (1, 1)
    assert info.pix_fmt == "yuv420p10le"
    assert info.duration_s == pytest.approx(1.0, abs=0.1)
    assert sum(stream.kind is StreamKind.AUDIO for stream in info.streams) == 1
    format_result = runner.run(
        (ffprobe, "-v", "error", "-show_format", "-print_format", "json", str(output_path))
    )
    assert format_result.ok, format_result.stderr
    assert json.loads(format_result.stdout)["format"]["tags"]["title"] == "phase3 synthetic source"


def test_multiple_audio_tracks_and_subtitles_survive_muxing(tmp_path: Path) -> None:
    runner, ffmpeg, ffprobe = _tools()
    input_path = tmp_path / "multi-track.mkv"
    output_path = tmp_path / "multi-track-upscaled.mkv"
    subtitles = tmp_path / "captions.srt"
    subtitles.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nSynthetic subtitle\n",
        encoding="utf-8",
    )
    _run(
        (
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=160x120:rate=24:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:sample_rate=48000:duration=2",
            "-i",
            str(subtitles),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-map",
            "3:s:0",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "pcm_s16le",
            "-c:s",
            "srt",
            "-metadata",
            "title=multi-track phase3 source",
            str(input_path),
        )
    )

    _upscale(input_path, output_path, target_height=120)

    info = _read_info(output_path, ffprobe)
    assert sum(stream.kind is StreamKind.AUDIO for stream in info.streams) == 2
    assert sum(stream.kind is StreamKind.SUBTITLE for stream in info.streams) == 1
    format_result = runner.run(
        (ffprobe, "-v", "error", "-show_format", "-print_format", "json", str(output_path))
    )
    assert format_result.ok, format_result.stderr
    assert json.loads(format_result.stdout)["format"]["tags"]["title"] == (
        "multi-track phase3 source"
    )
