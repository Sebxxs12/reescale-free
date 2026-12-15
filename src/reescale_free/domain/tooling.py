"""Pure helpers for judging the external tools: version parsing and requirements."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

# What the pipeline needs from FFmpeg. "Required" failures make `doctor` exit 1.
REQUIRED_ENCODERS = ("libx265",)
OPTIONAL_ENCODERS = ("libx264",)
REQUIRED_FILTERS = ("scale", "bwdif", "fieldmatch", "decimate", "idet")
OPTIONAL_FILTERS = ("yadif", "hqdn3d")

# Why each optional item matters, shown as a hint when it is missing.
OPTIONAL_REASONS = {
    "libx264": "only needed for --codec libx264",
    "yadif": "fallback deinterlacer",
    "hqdn3d": "only needed for --denoise",
}

_VERSION_RE = re.compile(r"^(?:ffmpeg|ffprobe) version\s+(\S+)", re.MULTILINE)
# Flags column, then a name starting with a word character. The column is 3 characters in
# `-filters` up to FFmpeg 7 ("TS."), 2 in FFmpeg 8 ("TS"), and 6 in `-encoders` ("V....D").
_ENTRY_RE = re.compile(r"^[ \t]*[A-Z.]{2,6}[ \t]+(\w[\w.+-]*)", re.MULTILINE)


class CheckStatus(Enum):
    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(frozen=True)
class Check:
    name: str
    status: CheckStatus
    detail: str = ""
    hint: str = ""


@dataclass(frozen=True)
class DoctorReport:
    checks: tuple[Check, ...]

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.status is CheckStatus.FAIL)

    @property
    def warnings(self) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.status is CheckStatus.WARN)

    @property
    def ok(self) -> bool:
        return not self.failures


def parse_tool_version(text: str) -> str | None:
    """Extract the version token from ``ffmpeg -version`` / ``ffprobe -version`` output.

    Handles release builds (``6.1.1-3ubuntu5``, ``n7.0.2``) and git builds
    (``N-117000-gabcdef``). Returns ``None`` if the text is not recognized.
    """
    match = _VERSION_RE.search(text)
    return match.group(1) if match else None


def parse_listing_names(text: str) -> frozenset[str]:
    """Names from ``ffmpeg -encoders`` or ``ffmpeg -filters`` output.

    Entries are one per line: a flags column (``V....D``, ``TS.``, ``...``)
    followed by the name. The ``-encoders`` listing has a ``------`` separator
    after its legend but ``-filters`` does not, so entries are recognized by
    their shape instead. Legend lines (``T.. = Timeline support``) have ``=``
    in the name position and are therefore skipped.
    """
    return frozenset(m.group(1) for m in _ENTRY_RE.finditer(text))


def install_hint(tool: str, platform: str) -> str:
    """Short, platform-aware instruction for obtaining a missing tool."""
    if tool in ("ffmpeg", "ffprobe"):
        if platform.startswith("win"):
            return "Install FFmpeg (for example `winget install Gyan.FFmpeg`) and add it to PATH."
        if platform == "darwin":
            return "Install FFmpeg with `brew install ffmpeg`."
        return "Install FFmpeg with your package manager (for example `sudo apt install ffmpeg`)."
    if tool == "realesrgan":
        return (
            "Download realesrgan-ncnn-vulkan from "
            "https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/releases, then pass "
            "--realesrgan-path or set REESCALE_REALESRGAN. "
            "Without it only the Lanczos engine will be available."
        )
    return ""
