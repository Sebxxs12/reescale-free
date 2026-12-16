"""Phase 4 integration tests for deinterlacing and inverse telecine."""

from __future__ import annotations

from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.probe import probe_media
from reescale_free.app.upscale import upscale_lanczos
from reescale_free.domain.models import JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.integration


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


def _make_interlaced_clip(tmp_path: Path, ffmpeg: str, runner: SubprocessRunner) -> Path:
    path = tmp_path / "interlaced.mkv"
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
            "testsrc2=size=320x240:rate=50:duration=2",
            "-vf",
            "tinterlace=mode=interleave_top",
            "-c:v",
            "mpeg2video",
            "-flags",
            "+ildct+ilme",
            str(path),
        ),
    )
    return path


def _make_telecined_clip(tmp_path: Path, ffmpeg: str, runner: SubprocessRunner) -> Path:
    path = tmp_path / "telecined.mkv"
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
            "testsrc2=size=320x240:rate=24000/1001:duration=3",
            "-vf",
            "telecine=pattern=23",
            "-c:v",
            "mpeg2video",
            "-flags",
            "+ildct+ilme",
            str(path),
        ),
    )
    return path


def _probe(path: Path, runner: SubprocessRunner, ffprobe: str, ffmpeg: str) -> MediaInfo:
    return probe_media(
        path,
        FFprobeAdapter(runner, ffprobe),
        FFmpegIdetAdapter(runner, ffmpeg),
    )


def _encode(
    input_path: Path,
    output_path: Path,
    runner: SubprocessRunner,
    ffmpeg: str,
    ffprobe: str,
) -> tuple[str, ...]:
    return upscale_lanczos(
        input_path,
        output_path,
        JobSettings(target_height=120, engine="lanczos", crf=30),
        reader=FFprobeAdapter(runner, ffprobe),
        scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
        command_builder=FFmpegCommandBuilder(ffmpeg),
        runner=runner,
    )


def test_interlaced_input_is_deinterlaced_to_progressive(tmp_path: Path) -> None:
    runner, ffmpeg, ffprobe = _tools()
    input_path = _make_interlaced_clip(tmp_path, ffmpeg, runner)
    input_info = _probe(input_path, runner, ffprobe, ffmpeg)
    assert input_info.scan_type is ScanType.INTERLACED

    output_path = tmp_path / "progressive.mkv"
    command = _encode(input_path, output_path, runner, ffmpeg, ffprobe)

    assert command[command.index("-vf") + 1].startswith("bwdif=mode=send_field,")
    output_info = FFprobeAdapter(runner, ffprobe).read(output_path)
    assert output_info.field_order == "progressive"


def test_telecined_input_is_decimated_to_23976_without_duplicate_frames(
    tmp_path: Path,
) -> None:
    runner, ffmpeg, ffprobe = _tools()
    input_path = _make_telecined_clip(tmp_path, ffmpeg, runner)
    input_info = _probe(input_path, runner, ffprobe, ffmpeg)
    assert input_info.scan_type is ScanType.TELECINED

    output_path = tmp_path / "ivtc.mkv"
    command = _encode(input_path, output_path, runner, ffmpeg, ffprobe)

    assert command[command.index("-vf") + 1].startswith("fieldmatch,decimate,")
    output_info = FFprobeAdapter(runner, ffprobe).read(output_path)
    assert output_info.fps == pytest.approx(24000 / 1001, rel=0.001)
    assert output_info.field_order == "progressive"

    count_output = _run(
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
            str(output_path),
        ),
    )
    assert int(count_output.strip()) == 72

    frame_hashes = _run(
        runner,
        (
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(output_path),
            "-map",
            "0:v:0",
            "-f",
            "framemd5",
            "-",
        ),
    )
    hashes = [
        line.rsplit(",", 1)[-1].strip()
        for line in frame_hashes.splitlines()
        if line and not line.startswith("#")
    ]
    assert len(hashes) == 72
    assert len(set(hashes)) == len(hashes)
