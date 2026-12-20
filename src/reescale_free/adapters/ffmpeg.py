"""FFmpeg command construction for the baseline Lanczos encode."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from fractions import Fraction
from pathlib import Path

from ..domain.aspect import target_dimensions
from ..domain.dedup import THUMB_HEIGHT, THUMB_WIDTH
from ..domain.filters import choose_filter_chain, deband_filter, resolve_in_color_matrix
from ..domain.lab import CropRegion
from ..domain.models import JobSettings, MediaInfo
from ..domain.tooling import parse_listing_names
from ..ports import CommandRunner

SUPPORTED_VIDEO_CODECS = frozenset({"libx264", "libx265", "hevc_nvenc", "h264_nvenc"})
NVENC_CODECS = frozenset({"hevc_nvenc", "h264_nvenc"})
MIN_CRF = 0
MAX_CRF = 51
SUPPORTED_FRAME_FORMATS = frozenset({"png", "jpg"})


class FFmpegCommandError(ValueError):
    """Raised when an encode command cannot be built from the supplied settings."""


def detect_ffmpeg_filters(runner: CommandRunner, executable: str) -> frozenset[str]:
    """Return the set of filter names supported by ``executable`` (empty on failure)."""
    result = runner.run((executable, "-hide_banner", "-filters"), timeout=15.0)
    if not result.ok:
        return frozenset()
    return parse_listing_names(result.stdout)


def detect_ffmpeg_encoders(runner: CommandRunner, executable: str) -> frozenset[str]:
    """Return the set of encoder names supported by ``executable`` (empty on failure)."""
    result = runner.run((executable, "-hide_banner", "-encoders"), timeout=15.0)
    if not result.ok:
        return frozenset()
    return parse_listing_names(result.stdout)


class FFmpegCommandBuilder:
    """Build FFmpeg commands without executing them or invoking a shell."""

    def __init__(
        self,
        executable: str,
        *,
        available_filters: Collection[str] | None = None,
    ) -> None:
        self._executable = executable
        self._available_filters = (
            frozenset(available_filters) if available_filters is not None else None
        )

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
        in_matrix = self._color_matrix(media_info, settings)
        filters = self._preprocessing_filters(media_info, settings)
        post = [
            f"scale={width}:{height}:flags=lanczos:in_color_matrix={in_matrix}:out_color_matrix=bt709",
            "setsar=1",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        ]
        if settings.deband:
            post.append(deband_filter(self._available_filters))
        filters = (*filters, *post)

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
                *self._video_encode_args(settings),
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
        preview_start: float = 0,
    ) -> tuple[str, ...]:
        if settings.frame_format not in SUPPORTED_FRAME_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_FRAME_FORMATS))
            raise FFmpegCommandError(f"frame format must be one of: {supported}")
        if preview_start < 0:
            raise FFmpegCommandError("preview start must be zero or greater")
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
        ]
        if preview_start > 0:
            args.extend(("-ss", f"{preview_start:g}"))
        args.extend(("-i", str(input_path), "-map", "0:v:0"))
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
        preview_start: float = 0,
        preview_seconds: float | None = None,
    ) -> tuple[str, ...]:
        if frame_rate <= 0:
            raise FFmpegCommandError("frame rate must be positive")
        if preview_start < 0:
            raise FFmpegCommandError("preview start must be zero or greater")
        if preview_seconds is not None and preview_seconds <= 0:
            raise FFmpegCommandError("preview duration must be greater than zero")
        width, height = self._encode_dimensions(media_info, settings)
        command: list[str] = [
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
        ]
        if preview_start > 0:
            command.extend(("-ss", f"{preview_start:g}"))
        if preview_seconds is not None:
            command.extend(("-t", f"{preview_seconds:g}"))
        post_filters = [
            f"scale={width}:{height}:flags=lanczos:out_color_matrix=bt709",
            "setsar=1",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        ]
        if settings.deband:
            post_filters.append(deband_filter(self._available_filters))
        command.extend(
            (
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
                ",".join(post_filters),
                *self._video_encode_args(settings),
                "-c:a",
                "copy",
                "-c:s",
                "copy",
            )
        )
        if preview_start > 0 or preview_seconds is not None:
            command.append("-shortest")
        command.append(str(output_path))
        return tuple(command)

    def build_encode_chunk(
        self,
        frame_pattern: Path,
        segment_path: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        frame_rate: Fraction,
    ) -> tuple[str, ...]:
        """Encode one chunk of upscaled frames into a video-only segment."""
        if frame_rate <= 0:
            raise FFmpegCommandError("frame rate must be positive")
        width, height = self._encode_dimensions(media_info, settings)
        post_filters = [
            f"scale={width}:{height}:flags=lanczos:out_color_matrix=bt709",
            "setsar=1",
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        ]
        if settings.deband:
            post_filters.append(deband_filter(self._available_filters))
        return (
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-framerate",
            f"{frame_rate.numerator}/{frame_rate.denominator}",
            "-start_number",
            "0",
            "-i",
            str(frame_pattern),
            "-vf",
            ",".join(post_filters),
            *self._video_encode_args(settings),
            "-an",
            "-sn",
            str(segment_path),
        )

    def build_concat_chunks(
        self,
        concat_list: Path,
        input_path: Path,
        output_path: Path,
        *,
        force: bool,
        preview_start: float = 0,
        preview_seconds: float | None = None,
    ) -> tuple[str, ...]:
        """Losslessly concatenate encoded chunk segments and mux source audio/subtitles."""
        if preview_start < 0:
            raise FFmpegCommandError("preview start must be zero or greater")
        if preview_seconds is not None and preview_seconds <= 0:
            raise FFmpegCommandError("preview duration must be greater than zero")
        command: list[str] = [
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y" if force else "-n",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
        ]
        if preview_start > 0:
            command.extend(("-ss", f"{preview_start:g}"))
        if preview_seconds is not None:
            command.extend(("-t", f"{preview_seconds:g}"))
        command.extend(
            (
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
                "-c",
                "copy",
            )
        )
        if preview_start > 0 or preview_seconds is not None:
            command.append("-shortest")
        command.append(str(output_path))
        return tuple(command)

    def build_extract_thumbnails(
        self,
        frame_pattern: Path,
        raw_output: Path,
    ) -> tuple[str, ...]:
        """Extract 32x18 grayscale raw thumbnails for fast perceptual frame deduplication."""
        return (
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-start_number",
            "0",
            "-i",
            str(frame_pattern),
            "-vf",
            f"scale={THUMB_WIDTH}:{THUMB_HEIGHT},format=gray",
            "-f",
            "rawvideo",
            str(raw_output),
        )

    @staticmethod
    def _video_encode_args(settings: JobSettings) -> tuple[str, ...]:
        color_tags = (
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        )
        if settings.codec == "hevc_nvenc":
            return (
                "-c:v",
                "hevc_nvenc",
                "-pix_fmt",
                "p010le",
                *color_tags,
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                str(settings.crf),
                "-b:v",
                "0",
            )
        if settings.codec == "h264_nvenc":
            return (
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                *color_tags,
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                str(settings.crf),
                "-b:v",
                "0",
            )
        return (
            "-c:v",
            settings.codec,
            "-pix_fmt",
            "yuv420p10le",
            *color_tags,
            "-crf",
            str(settings.crf),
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
    def _color_matrix(media_info: MediaInfo, settings: JobSettings) -> str:
        try:
            return resolve_in_color_matrix(
                settings.color_matrix,
                height=media_info.height,
                color_space=media_info.color_space,
            )
        except ValueError as exc:
            raise FFmpegCommandError(str(exc)) from exc

    def _preprocessing_filters(
        self, media_info: MediaInfo, settings: JobSettings
    ) -> tuple[str, ...]:
        try:
            return choose_filter_chain(
                media_info.scan_type,
                deinterlace=settings.deinterlace,
                denoise=settings.denoise,
                available_filters=self._available_filters,
            )
        except ValueError as exc:
            raise FFmpegCommandError(str(exc)) from exc


class FFmpegLabImageBuilder:
    """Build FFmpeg commands for zoomed nearest-neighbour crops and labelled contact sheets."""

    def __init__(self, executable: str) -> None:
        self._executable = executable

    def build_extract_crop(
        self,
        video_path: Path,
        timestamp: float,
        crop: CropRegion,
        out_size: tuple[int, int],
        output_png: Path,
    ) -> tuple[str, ...]:
        if timestamp < 0:
            raise FFmpegCommandError("timestamp must be zero or greater")
        out_w, out_h = out_size
        if out_w < 2 or out_h < 2:
            raise FFmpegCommandError("output panel dimensions must be at least 2x2")
        vf = f"{crop.as_ffmpeg_filter()},scale={out_w}:{out_h}:flags=neighbor,setsar=1"
        command: list[str] = [
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y",
        ]
        if timestamp > 0:
            command.extend(("-ss", f"{timestamp:g}"))
        command.extend(
            (
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                vf,
                str(output_png),
            )
        )
        return tuple(command)

    def build_compose_comparison(
        self,
        columns: Sequence[tuple[Path, Path]],
        output_png: Path,
    ) -> tuple[str, ...]:
        if not columns:
            raise FFmpegCommandError("at least one column is required to compose comparison.png")
        command: list[str] = [
            self._executable,
            "-hide_banner",
            "-nostdin",
            "-y",
        ]
        filter_parts: list[str] = []
        col_labels: list[str] = []
        for idx, (label_png, panel_png) in enumerate(columns):
            command.extend(("-i", str(label_png), "-i", str(panel_png)))
            in_label = idx * 2
            in_panel = idx * 2 + 1
            col_tag = f"col{idx}"
            filter_parts.append(f"[{in_label}:v][{in_panel}:v]vstack=inputs=2[{col_tag}]")
            col_labels.append(f"[{col_tag}]")
        if len(columns) == 1:
            filter_complex = filter_parts[0]
            map_tag = "[col0]"
        else:
            filter_parts.append(f"{''.join(col_labels)}hstack=inputs={len(columns)}[out]")
            filter_complex = ";".join(filter_parts)
            map_tag = "[out]"
        command.extend(
            (
                "-filter_complex",
                filter_complex,
                "-map",
                map_tag,
                "-frames:v",
                "1",
                str(output_png),
            )
        )
        return tuple(command)
