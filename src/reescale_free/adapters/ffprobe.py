"""Read media metadata from ffprobe's JSON output."""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

from ..domain.models import MediaInfo, StreamInfo, StreamKind
from ..ports import CommandRunner

FFPROBE_TIMEOUT_S = 30.0


class FFprobeError(RuntimeError):
    """Raised when ffprobe cannot inspect a file or returns invalid metadata."""


class FFprobeAdapter:
    """MediaInfoReader implementation backed by ffprobe."""

    def __init__(self, runner: CommandRunner, executable: str) -> None:
        self._runner = runner
        self._executable = executable

    def read(self, path: Path) -> MediaInfo:
        return read_media_info(path, self._executable, self._runner)


def read_media_info(path: Path, executable: str, runner: CommandRunner) -> MediaInfo:
    """Run ffprobe and parse the first video stream and all media streams."""
    command = (
        executable,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        str(path),
    )
    result = runner.run(command, timeout=FFPROBE_TIMEOUT_S)
    if not result.ok:
        detail = _first_line(result.stderr) or f"exit code {result.returncode}"
        raise FFprobeError(f"ffprobe could not inspect {path}: {detail}")
    return parse_ffprobe_json(path, result.stdout)


def parse_ffprobe_json(path: Path, output: str) -> MediaInfo:
    """Convert ffprobe JSON into the package's immutable media model."""
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as exc:
        raise FFprobeError(f"ffprobe returned invalid JSON: {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise FFprobeError("ffprobe JSON must contain an object")
    raw_streams = payload.get("streams")
    if not isinstance(raw_streams, list):
        raise FFprobeError("ffprobe JSON is missing its streams list")

    video_streams = [
        stream
        for stream in raw_streams
        if isinstance(stream, dict) and stream.get("codec_type") == "video"
    ]
    if not video_streams:
        raise FFprobeError("input has no video stream")
    video = video_streams[0]

    width = _positive_int(video.get("width"), "video width")
    height = _positive_int(video.get("height"), "video height")
    fps = _parse_fps(video.get("avg_frame_rate")) or _parse_fps(video.get("r_frame_rate"))
    if fps is None:
        raise FFprobeError("ffprobe did not report a valid video frame rate")

    format_info = payload.get("format")
    format_info = format_info if isinstance(format_info, dict) else {}
    duration_s = _parse_seconds(format_info.get("duration"))
    if duration_s is None:
        duration_s = _parse_seconds(video.get("duration"))
    if duration_s is None:
        raise FFprobeError("ffprobe did not report a valid media duration")

    sar = _parse_ratio(video.get("sample_aspect_ratio"), "sample aspect ratio")
    dar = _parse_ratio(video.get("display_aspect_ratio"), "display aspect ratio")
    if sar is None and dar is not None:
        derived_sar = Fraction(dar[0] * height, dar[1] * width)
        sar = (derived_sar.numerator, derived_sar.denominator)
    sar = sar or (1, 1)
    if dar is None:
        derived_dar = Fraction(width * sar[0], height * sar[1])
        dar = (derived_dar.numerator, derived_dar.denominator)

    streams = tuple(_parse_stream(stream) for stream in raw_streams)
    field_order = video.get("field_order")
    if not isinstance(field_order, str) or not field_order.strip():
        field_order = "unknown"

    bitrate_kbps = _parse_bitrate_kbps(video.get("bit_rate"))
    if bitrate_kbps is None:
        bitrate_kbps = _parse_bitrate_kbps(format_info.get("bit_rate"))

    return MediaInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        codec=_string_or_unknown(video.get("codec_name")),
        pix_fmt=_string_or_unknown(video.get("pix_fmt")),
        field_order=field_order.casefold(),
        sar=sar,
        dar=dar,
        streams=streams,
        bitrate_kbps=bitrate_kbps,
        color_space=_string_or_unknown(video.get("color_space")).casefold(),
        color_primaries=_string_or_unknown(video.get("color_primaries")).casefold(),
        color_transfer=_string_or_unknown(video.get("color_transfer")).casefold(),
    )


def _parse_bitrate_kbps(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        bps = int(str(value).strip())
    except ValueError:
        return None
    if bps <= 0:
        return None
    return max(1, round(bps / 1000))


def _parse_stream(stream: object) -> StreamInfo:
    if not isinstance(stream, dict):
        raise FFprobeError("ffprobe returned a malformed stream entry")

    index = stream.get("index")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise FFprobeError("ffprobe returned a stream without a valid index")

    kind_name = stream.get("codec_type")
    kinds = {
        "video": StreamKind.VIDEO,
        "audio": StreamKind.AUDIO,
        "subtitle": StreamKind.SUBTITLE,
    }
    kind = (
        kinds.get(kind_name, StreamKind.OTHER) if isinstance(kind_name, str) else StreamKind.OTHER
    )
    tags = stream.get("tags")
    language = tags.get("language") if isinstance(tags, dict) else None
    if not isinstance(language, str) or not language.strip():
        language = None

    return StreamInfo(
        index=index,
        kind=kind,
        codec=_string_or_unknown(stream.get("codec_name")),
        language=language,
    )


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise FFprobeError(f"ffprobe returned an invalid {label}")
    return value


def _parse_fps(value: object) -> float | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    try:
        rate = float(Fraction(str(value)))
    except (ValueError, ZeroDivisionError):
        return None
    return rate if math.isfinite(rate) and rate > 0 else None


def _parse_seconds(value: object) -> float | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _parse_ratio(value: object, label: str) -> tuple[int, int] | None:
    if value is None or value in ("", "N/A", "0:0", "0/0", "0:1", "0/1"):
        return None
    try:
        ratio = Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError) as exc:
        raise FFprobeError(f"ffprobe returned an invalid {label}: {value!r}") from exc
    if ratio <= 0:
        raise FFprobeError(f"ffprobe returned an invalid {label}: {value!r}")
    return ratio.numerator, ratio.denominator


def _string_or_unknown(value: object) -> str:
    return value if isinstance(value, str) and value else "unknown"


def _first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""
