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


def install_hint(tool: str, platform: str, data_dir: str | None = None) -> str:
    """Short, platform-aware instruction for obtaining a missing tool."""
    if tool in ("ffmpeg", "ffprobe"):
        if platform.startswith("win"):
            return "Install FFmpeg (for example `winget install Gyan.FFmpeg`) and add it to PATH."
        if platform == "darwin":
            return "Install FFmpeg with `brew install ffmpeg`."
        return "Install FFmpeg with your package manager (for example `sudo apt install ffmpeg`)."
    if tool == "realesrgan":
        where = f" Unzip it into {data_dir} (searched automatically)," if data_dir else ""
        return (
            f"Download the {realesrgan_asset(platform)} zip from {REALESRGAN_RELEASES}.{where} "
            "or pass --realesrgan-path or set REESCALE_REALESRGAN to the executable. "
            "Keep the models/ folder next to the executable. "
            "Without it only the Lanczos engine will be available."
        )
    return ""


REALESRGAN_RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases"

# Model files the default pipeline needs (``models/`` next to the executable), and the
# optional ones used by ``--model realesrgan-x4plus-anime``.
REQUIRED_MODEL_FILES = tuple(
    f"realesr-animevideov3-x{scale}.{ext}" for scale in (2, 3, 4) for ext in ("param", "bin")
)
OPTIONAL_MODEL_FILES = ("realesrgan-x4plus-anime.param", "realesrgan-x4plus-anime.bin")

SMOKE_TEST_SIZE = 64
SMOKE_TEST_SCALE = 2


def realesrgan_asset(platform: str) -> str:
    """Name fragment of the official ncnn-vulkan release asset for ``platform``."""
    if platform.startswith("win"):
        return "realesrgan-ncnn-vulkan-*-windows"
    if platform == "darwin":
        return "realesrgan-ncnn-vulkan-*-macos"
    return "realesrgan-ncnn-vulkan-*-ubuntu"


@dataclass(frozen=True)
class GpuDevice:
    """A Vulkan device as numbered by ncnn (the value ``-g`` expects)."""

    index: int
    name: str

    @property
    def discrete(self) -> bool:
        """Best-effort guess: integrated GPUs usually say "Graphics" with no model number."""
        lowered = self.name.lower()
        if any(token in lowered for token in ("llvmpipe", "swiftshader", "software")):
            return False
        if any(token in lowered for token in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
            return True
        return bool(
            "radeon rx" in lowered or "radeon pro" in lowered or re.search(r"\barc\b", lowered)
        )


@dataclass(frozen=True)
class SmokeTestResult:
    """Outcome of upscaling one tiny generated image with the AI engine."""

    ok: bool
    seconds: float = 0.0
    output_size: tuple[int, int] | None = None
    devices: tuple[GpuDevice, ...] = ()
    error: str = ""


# ncnn prints one capability line per device, e.g.
# "[0 NVIDIA GeForce RTX 4060 Laptop GPU]  queueC=2[8]  queueG=0[16]  queueT=1[2]".
_DEVICE_RE = re.compile(r"^\[(\d+) ([^\]]+)\]\s+queueC=", re.MULTILINE)


def parse_ncnn_devices(text: str) -> tuple[GpuDevice, ...]:
    """Vulkan devices listed in an ncnn-vulkan program's stderr, in index order."""
    found: dict[int, str] = {}
    for match in _DEVICE_RE.finditer(text):
        found.setdefault(int(match.group(1)), match.group(2).strip())
    return tuple(GpuDevice(index, name) for index, name in sorted(found.items()))


def preferred_gpu(devices: tuple[GpuDevice, ...]) -> GpuDevice | None:
    """The first discrete GPU, or the first device when none looks discrete."""
    for device in devices:
        if device.discrete:
            return device
    return devices[0] if devices else None
