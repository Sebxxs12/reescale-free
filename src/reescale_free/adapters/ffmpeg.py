"""FFmpeg command construction for the baseline Lanczos encode."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from ..domain.aspect import target_dimensions
from ..domain.filters import choose_filter_chain
from ..domain.models import JobSettings, MediaInfo

SUPPORTED_VIDEO_CODECS = frozenset({"libx264", "libx265"})
MIN_CRF = 0
MAX_CRF = 51
SUPPORTED_FRAME_FORMATS = frozenset({"png", "jpg"})


class FFmpegCommandError(ValueError):
    """Raised when an encode command cannot be built from the supplied settings."""


class FFmpegCommandBuilder:
    """Build FFmpeg commands without executing them or invoking a shell."""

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
        preview_start: float = 0,
        preview_seconds: float | None = None,
    ) -> tuple[str, ...]:
        width, height = self._encode_dimensions(media_info, settings)
        filters = self._preprocessing_filters(media_info, settings)
        filters = (*filters, f"scale={width}:{height}:flags=lanczos", "setsar=1")

        if preview_start < 0:
            raise FFmpegCommandError("preview start must be zero or greater")
        if preview_seconds is not None and preview_seconds <= 0:
            raise FFmpegCommandError("preview duration must be greater than zero")

        command = [
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y" if force else "-n",
        ]
        if preview_start > 0:
            command.extend(("-ss", f"{preview_start:g}"))
        command.extend(("-i", str(input_path)))
        if preview_seconds is not None:
            command.extend(("-t", f"{preview_seconds:g}"))
        command.extend(
            (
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
        )
        return tuple(command)

    def build_extract_frames(
        self,
        input_path: Path,
        frame_pattern: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        *,
        start_frame: int = 0,
        frame_count: int | None = None,
    ) -> tuple[str, ...]:
        if settings.frame_format not in SUPPORTED_FRAME_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_FRAME_FORMATS))
            raise FFmpegCommandError(f"frame format must be one of: {supported}")
        filters = list(self._preprocessing_filters(media_info, settings))
        if start_frame < 0:
            raise FFmpegCommandError("start frame must be zero or greater")
        if frame_count is not None:
            if frame_count < 1:
                raise FFmpegCommandError("frame count must be one or greater")
            filters.append(f"trim=start_frame={start_frame}:end_frame={start_frame + frame_count}")
            filters.append("setpts=PTS-STARTPTS")
        args = [
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
        ]
        if filters:
            args.extend(("-vf", ",".join(filters)))
        args.extend(("-fps_mode", "passthrough", "-start_number", "0"))
        if settings.frame_format == "jpg":
            args.extend(("-q:v", "2"))
        args.append(str(frame_pattern))
        return tuple(args)

    def build_from_frames(
        self,
        frame_pattern: Path,
        input_path: Path,
        output_path: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        frame_rate: Fraction,
        *,
        force: bool,
    ) -> tuple[str, ...]:
        if frame_rate <= 0:
            raise FFmpegCommandError("frame rate must be positive")
        width, height = self._encode_dimensions(media_info, settings)
        return (
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y" if force else "-n",
            "-framerate",
            f"{frame_rate.numerator}/{frame_rate.denominator}",
            "-start_number",
            "0",
            "-i",
            str(frame_pattern),
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-map",
            "1:s?",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-vf",
            f"scale={width}:{height}:flags=lanczos,setsar=1",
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

    @staticmethod
    def _encode_dimensions(media_info: MediaInfo, settings: JobSettings) -> tuple[int, int]:
        if settings.codec not in SUPPORTED_VIDEO_CODECS:
            supported = ", ".join(sorted(SUPPORTED_VIDEO_CODECS))
            raise FFmpegCommandError(f"codec must be one of: {supported}")
        if not MIN_CRF <= settings.crf <= MAX_CRF:
            raise FFmpegCommandError(f"CRF must be between {MIN_CRF} and {MAX_CRF}")
        try:
            return target_dimensions(
                media_info.width,
                media_info.height,
                media_info.sar,
                settings.target_height,
            )
        except ValueError as exc:
            raise FFmpegCommandError(str(exc)) from exc

    @staticmethod
    def _preprocessing_filters(media_info: MediaInfo, settings: JobSettings) -> tuple[str, ...]:
        try:
            return choose_filter_chain(
                media_info.scan_type,
                deinterlace=settings.deinterlace,
                denoise=settings.denoise,
            )
        except ValueError as exc:
            raise FFmpegCommandError(str(exc)) from exc
