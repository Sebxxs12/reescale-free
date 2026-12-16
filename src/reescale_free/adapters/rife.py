"""RIFE NCNN Vulkan frame interpolation adapter."""

from __future__ import annotations

from pathlib import Path

from ..domain.models import JobSettings
from ..ports import CommandRunner

SUPPORTED_INTERPOLATION_SCALES = frozenset({2, 3, 4})
SUPPORTED_MODELS = frozenset({"rife-v4", "rife-v4.6", "rife-v4.25"})


class RIFEError(RuntimeError):
    """Raised when RIFE cannot interpolate the requested frames."""


class RIFEInterpolator:
    """Run the external RIFE NCNN Vulkan executable."""

    name = "rife"

    def __init__(self, runner: CommandRunner, executable: str) -> None:
        self._runner = runner
        self._executable = executable

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        if settings.interpolation != "rife":
            raise RIFEError("interpolation must be rife")
        if settings.interpolation_scale not in SUPPORTED_INTERPOLATION_SCALES:
            supported = ", ".join(str(scale) for scale in sorted(SUPPORTED_INTERPOLATION_SCALES))
            raise RIFEError(f"interpolation scale must be one of: {supported}")

        model = settings.rife_model
        if model not in SUPPORTED_MODELS:
            supported = ", ".join(sorted(SUPPORTED_MODELS))
            raise RIFEError(f"RIFE model must be one of: {supported}")

        source_frames = tuple(src.glob(f"*.{settings.frame_format}"))
        target_count = (
            len(source_frames) * settings.interpolation_scale
            if source_frames
            else settings.interpolation_scale
        )
        if target_count < 2:
            raise RIFEError("RIFE needs at least one source frame")

        args = [
            self._executable,
            "-i",
            str(src),
            "-o",
            str(dst),
            "-n",
            str(target_count),
            "-m",
            model,
            "-g",
            str(settings.gpu_id),
        ]
        if settings.temporal_tta:
            args.append("-z")
        args.extend(
            (
                "-f",
                f"frame_%08d.{settings.frame_format}",
            )
        )
        return tuple(args)

    def interpolate_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        result = self._runner.run(self.build_command(src, dst, settings))
        if not result.ok:
            detail = result.stderr.strip().splitlines()
            message = detail[0] if detail else f"exit code {result.returncode}"
            raise RIFEError(f"RIFE failed: {message}")
