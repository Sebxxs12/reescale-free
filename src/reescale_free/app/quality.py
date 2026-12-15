"""Build and run quality comparison commands."""

from __future__ import annotations

from pathlib import Path

from ..ports import CommandRunner


class QualityError(RuntimeError):
    """Raised when a quality comparison cannot be built or run."""


def build_compare_command(
    ffmpeg: str,
    first: Path,
    second: Path,
    output: Path,
    *,
    timestamp: float = 0,
    duration: float = 5,
    force: bool = False,
) -> tuple[str, ...]:
    if timestamp < 0:
        raise QualityError("timestamp must be zero or greater")
    if duration <= 0:
        raise QualityError("duration must be greater than zero")
    return (
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y" if force else "-n",
        "-ss",
        f"{timestamp:g}",
        "-i",
        str(first),
        "-ss",
        f"{timestamp:g}",
        "-i",
        str(second),
        "-t",
        f"{duration:g}",
        "-filter_complex",
        "[0:v]scale=640:-2[a];[1:v]scale=640:-2[b];[a][b]hstack=inputs=2",
        "-map",
        "0:a?",
        str(output),
    )


def build_metric_command(
    ffmpeg: str,
    first: Path,
    second: Path,
    metric: str,
) -> tuple[str, ...]:
    if metric not in {"psnr", "ssim"}:
        raise QualityError("metric must be psnr or ssim")
    return (
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-i",
        str(first),
        "-i",
        str(second),
        "-lavfi",
        f"[0:v][1:v]{metric}",
        "-f",
        "null",
        "-",
    )


def run_quality_command(
    runner: CommandRunner,
    command: tuple[str, ...],
    *,
    failure: str,
) -> str:
    result = runner.run(command)
    if not result.ok:
        detail = result.stderr.strip().splitlines()
        message = detail[0] if detail else f"exit code {result.returncode}"
        raise QualityError(f"{failure}: {message}")
    return result.stderr or result.stdout
