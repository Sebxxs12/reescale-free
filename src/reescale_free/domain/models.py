"""Core data models shared by every layer. All models are immutable."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class ScanType(Enum):
    """How the video frames were captured/stored."""

    PROGRESSIVE = "progressive"
    INTERLACED = "interlaced"
    TELECINED = "telecined"
    UNKNOWN = "unknown"


class StreamKind(Enum):
    VIDEO = "video"
    AUDIO = "audio"
    SUBTITLE = "subtitle"
    OTHER = "other"


@dataclass(frozen=True)
class CommandResult:
    """Outcome of running an external command."""

    args: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@dataclass(frozen=True)
class StreamInfo:
    index: int
    kind: StreamKind
    codec: str
    language: str | None = None


@dataclass(frozen=True)
class MediaInfo:
    """What we know about an input media file."""

    path: Path
    width: int
    height: int
    fps: float
    duration_s: float
    codec: str
    pix_fmt: str
    scan_type: ScanType = ScanType.UNKNOWN
    sar: tuple[int, int] = (1, 1)
    streams: tuple[StreamInfo, ...] = field(default_factory=tuple)
    field_order: str = "unknown"
    dar: tuple[int, int] = (1, 1)
    bitrate_kbps: int | None = None
    color_space: str = "unknown"
    color_primaries: str = "unknown"
    color_transfer: str = "unknown"


# Sentinels for "decide after looking at the input".
ENGINE_AUTO = "auto"  # JobSettings.engine: use Real-ESRGAN when installed, else Lanczos
SCALE_AUTO = 0  # JobSettings.scale: pick the model factor that best fits the target height


@dataclass(frozen=True)
class JobSettings:
    """User-facing options for one upscale job."""

    target_height: int = 1080
    engine: str = "realesrgan"
    model: str = "realesr-animevideov3"
    scale: int = 2
    codec: str = "libx265"
    crf: int = 20
    deinterlace: str = "auto"
    denoise: bool | str = False
    deband: bool = False
    color_matrix: str = "auto"
    gpu_id: int = 0
    tile_size: int = 0
    frame_format: str = "png"
    chunk_size: int = 1000
    dedup: bool = False
    dedup_threshold: float = 0.8
    interpolation: str = "off"
    interpolation_scale: int = 2
    rife_model: str = "rife-v4"
    temporal_tta: bool = False


@dataclass(frozen=True)
class EngineRelease:
    """Pinned upstream release archive for an external AI upscaling engine."""

    name: str
    version: str
    platform: str
    url: str
    size_bytes: int
    sha256: str
    executable_name: str
