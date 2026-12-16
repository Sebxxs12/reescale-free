"""Real-ESRGAN NCNN Vulkan frame upscaling adapter."""

from __future__ import annotations

from pathlib import Path

from ..domain.models import JobSettings
from ..ports import CommandRunner

SUPPORTED_MODELS = frozenset(
    {
        "realesr-animevideov3",
        "realesrgan-x4plus",
        "realesrgan-x4plus-anime",
        "realesrnet-x4plus",
    }
)
SUPPORTED_SCALES = frozenset({2, 3, 4})
SUPPORTED_FRAME_FORMATS = frozenset({"png", "jpg"})


class RealESRGANError(RuntimeError):
    """Raised when Real-ESRGAN cannot upscale the requested frames."""


class RealESRGANEngine:
    """Run the external Real-ESRGAN NCNN Vulkan executable."""

    name = "realesrgan"

    def __init__(self, runner: CommandRunner, executable: str) -> None:
        self._runner = runner
        self._executable = executable

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        if settings.model not in SUPPORTED_MODELS:
            supported = ", ".join(sorted(SUPPORTED_MODELS))
            raise RealESRGANError(f"model must be one of: {supported}")
        if settings.scale not in SUPPORTED_SCALES:
            supported = ", ".join(str(scale) for scale in sorted(SUPPORTED_SCALES))
            raise RealESRGANError(f"scale must be one of: {supported}")
        if settings.gpu_id < 0:
            raise RealESRGANError("GPU id must be zero or greater")
        if settings.tile_size < 0:
            raise RealESRGANError("tile size must be zero or greater")
        if settings.frame_format not in SUPPORTED_FRAME_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_FRAME_FORMATS))
            raise RealESRGANError(f"frame format must be one of: {supported}")

        return (
            self._executable,
            "-i",
            str(src),
            "-o",
            str(dst),
            "-n",
            settings.model,
            "-s",
            str(settings.scale),
            "-f",
            settings.frame_format,
            "-g",
            str(settings.gpu_id),
            "-t",
            str(settings.tile_size),
        )

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        result = self._runner.run(self.build_command(src, dst, settings))
        if not result.ok:
            detail = result.stderr.strip().splitlines()
            message = detail[0] if detail else f"exit code {result.returncode}"
            raise RealESRGANError(f"Real-ESRGAN failed: {message}")
