"""FFmpeg command construction for the baseline Lanczos encode."""

from __future__ import annotations

from pathlib import Path

from ..domain.aspect import target_dimensions
from ..domain.filters import choose_filter_chain
from ..domain.models import JobSettings, MediaInfo

SUPPORTED_VIDEO_CODECS = frozenset({"libx264", "libx265"})
MIN_CRF = 0
MAX_CRF = 51


class FFmpegCommandError(ValueError):
    """Raised when an encode command cannot be built from the supplied settings."""


class FFmpegCommandBuilder:
    """Build an FFmpeg command without executing it or invoking a shell."""

    def __init__(self, executable: str) -> None:
        self._executable = executable

    def build(
        self,
        input_path: Path,
        output_path: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        *,
        force: bool = False,
    ) -> tuple[str, ...]:
        if settings.codec not in SUPPORTED_VIDEO_CODECS:
            supported = ", ".join(sorted(SUPPORTED_VIDEO_CODECS))
            raise FFmpegCommandError(f"codec must be one of: {supported}")
        if not MIN_CRF <= settings.crf <= MAX_CRF:
            raise FFmpegCommandError(f"CRF must be between {MIN_CRF} and {MAX_CRF}")
        try:
            width, height = target_dimensions(
                media_info.width,
                media_info.height,
                media_info.sar,
                settings.target_height,
            )
        except ValueError as exc:
            raise FFmpegCommandError(str(exc)) from exc

        try:
            filters = choose_filter_chain(
                media_info.scan_type,
                deinterlace=settings.deinterlace,
                denoise=settings.denoise,
            )
        except ValueError as exc:
            raise FFmpegCommandError(str(exc)) from exc
        filters = (*filters, f"scale={width}:{height}:flags=lanczos", "setsar=1")

        return (
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y" if force else "-n",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-map",
            "0:s?",
            "-map_metadata",
            "0",
            "-map_chapters",
            "0",
            "-vf",
            ",".join(filters),
            "-c:v",
            settings.codec,
            "-pix_fmt",
            "yuv420p10le",
            "-crf",
            str(settings.crf),
            "-c:a",
            "copy",
            "-c:s",
            "copy",
            str(output_path),
        )
