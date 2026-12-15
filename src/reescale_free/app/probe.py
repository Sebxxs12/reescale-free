"""Probe a media file and return typed metadata."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ..domain.models import MediaInfo
from ..ports import MediaInfoReader, ScanTypeDetector


class ProbeError(RuntimeError):
    """Raised when media metadata or its scan type cannot be determined."""


def probe_media(path: Path, reader: MediaInfoReader, scan_detector: ScanTypeDetector) -> MediaInfo:
    """Read media metadata and classify its scan type through injected ports."""
    info = reader.read(path)
    scan_type = scan_detector.detect(path, field_order=info.field_order)
    return replace(info, scan_type=scan_type)


def media_info_to_dict(info: MediaInfo) -> dict[str, object]:
    """Return a JSON-serializable representation of media metadata."""
    return {
        "path": str(info.path),
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "duration_s": info.duration_s,
        "codec": info.codec,
        "pix_fmt": info.pix_fmt,
        "scan_type": info.scan_type.value,
        "field_order": info.field_order,
        "sar": _format_ratio(info.sar),
        "dar": _format_ratio(info.dar),
        "streams": [
            {
                "index": stream.index,
                "kind": stream.kind.value,
                "codec": stream.codec,
                "language": stream.language,
            }
            for stream in info.streams
        ],
    }


def format_media_info(info: MediaInfo) -> str:
    """Format the most useful metadata for terminal output."""
    lines = [
        f"File: {info.path}",
        f"Resolution: {info.width}x{info.height}",
        f"Frame rate: {info.fps:.3f} fps",
        f"Duration: {info.duration_s:.3f} s",
        f"Video: {info.codec} ({info.pix_fmt})",
        f"Scan type: {info.scan_type.value}",
        f"Field order: {info.field_order}",
        f"SAR/DAR: {_format_ratio(info.sar)} / {_format_ratio(info.dar)}",
        "Streams:",
    ]
    if info.streams:
        lines.extend(
            f"  #{stream.index} {stream.kind.value}: {stream.codec}"
            + (f" ({stream.language})" if stream.language else "")
            for stream in info.streams
        )
    else:
        lines.append("  none")
    return "\n".join(lines)


def format_media_info_json(info: MediaInfo) -> str:
    """Serialize media information as indented JSON for CLI output."""
    return json.dumps(media_info_to_dict(info), indent=2)


def _format_ratio(ratio: tuple[int, int]) -> str:
    return f"{ratio[0]}:{ratio[1]}"
