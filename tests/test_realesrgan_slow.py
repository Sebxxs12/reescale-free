"""Opt-in end-to-end checks requiring a working Real-ESRGAN installation."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.realesrgan import RealESRGANDiagnostics, RealESRGANEngine
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.upscale import upscale_lanczos, upscale_realesrgan
from reescale_free.domain.models import JobSettings

pytestmark = pytest.mark.slow


def _run(runner: SubprocessRunner, args: tuple[str, ...]) -> str:
    result = runner.run(args, timeout=180)
    assert result.ok, result.stderr
    return result.stdout


def _compare_metric(
    runner: SubprocessRunner,
    ffmpeg: str,
    first: Path,
    second: Path,
    metric: str,
) -> float:
    result = runner.run(
        (
            ffmpeg,
            "-hide_banner",
            "-i",
            str(first),
            "-i",
            str(second),
            "-lavfi",
            f"[0:v][1:v]{metric}",
            "-f",
            "null",
            "-",
        ),
        timeout=180,
    )
    assert result.ok, result.stderr
    pattern = r"average:([0-9.]+)" if metric == "psnr" else r"All:([0-9.]+)"
    matches = re.findall(pattern, result.stderr + result.stdout)
    assert matches, result.stderr
    return float(matches[-1])


def test_ten_frames_upscale_and_quality_metrics(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    ffprobe = locator.which("ffprobe")
    realesrgan = os.environ.get("REESCALE_REALESRGAN") or locator.which("realesrgan-ncnn-vulkan")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("FFmpeg and ffprobe are required for this slow test")
    if realesrgan is None or not Path(realesrgan).is_file():
        pytest.skip("realesrgan-ncnn-vulkan is not installed")

    runner = SubprocessRunner()
    source = tmp_path / "ten-frames.mkv"
    ai_output = tmp_path / "ai.mkv"
    lanczos_output = tmp_path / "lanczos.mkv"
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
            "-frames:v",
            "10",
            "-c:v",
            "ffv1",
            str(source),
        ),
    )

    reader = FFprobeAdapter(runner, ffprobe)
    scan_detector = FFmpegIdetAdapter(runner, ffmpeg)
    command_builder = FFmpegCommandBuilder(ffmpeg)
    upscale_realesrgan(
        source,
        ai_output,
        JobSettings(target_height=120, engine="realesrgan", scale=2),
        reader=reader,
        scan_detector=scan_detector,
        command_builder=command_builder,
        engine=RealESRGANEngine(runner, realesrgan),
        runner=runner,
    )
    upscale_lanczos(
        source,
        lanczos_output,
        JobSettings(target_height=120, engine="lanczos", crf=30),
        reader=reader,
        scan_detector=scan_detector,
        command_builder=command_builder,
        runner=runner,
    )

    frame_count = _run(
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
            str(ai_output),
        ),
    )
    assert int(frame_count.strip()) == 10

    psnr = _compare_metric(runner, ffmpeg, ai_output, lanczos_output, "psnr")
    ssim = _compare_metric(runner, ffmpeg, ai_output, lanczos_output, "ssim")
    record_property("psnr_vs_lanczos", psnr)
    record_property("ssim_vs_lanczos", ssim)
    print(f"Real-ESRGAN vs Lanczos: PSNR={psnr:.2f} dB, SSIM={ssim:.5f}")
    assert psnr > 0
    assert 0 <= ssim <= 1


def test_doctor_gpu_smoke_test_upscales_64x64_to_128x128() -> None:
    locator = PathToolLocator()
    realesrgan = locator.which(os.environ.get("REESCALE_REALESRGAN") or "realesrgan-ncnn-vulkan")
    if realesrgan is None:
        pytest.skip("realesrgan-ncnn-vulkan is not installed")

    result = RealESRGANDiagnostics(SubprocessRunner()).smoke_test(
        realesrgan, gpu_id=0, timeout=120.0
    )
    assert result.ok, result.error
    assert result.output_size == (128, 128)
