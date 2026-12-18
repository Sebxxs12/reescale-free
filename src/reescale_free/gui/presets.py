"""UI presets, target resolutions and source verdict helpers (pure Python)."""

from __future__ import annotations

from dataclasses import dataclass

from ..domain.filters import is_heavily_compressed
from ..domain.models import ENGINE_AUTO, SCALE_AUTO, MediaInfo, ScanType


@dataclass(frozen=True)
class UiPreset:
    """User-friendly preset shown as a single pill button in the GUI."""

    key: str
    label_en: str
    label_es: str
    engine: str
    model: str
    scale: int
    denoise: str
    deband: bool
    deinterlace: str
    codec: str
    crf: int


UI_PRESETS: tuple[UiPreset, ...] = (
    UiPreset(
        key="clean",
        label_en="Clean anime",
        label_es="Anime limpio",
        engine=ENGINE_AUTO,
        model="realesr-animevideov3",
        scale=SCALE_AUTO,
        denoise="off",
        deband=False,
        deinterlace="off",
        codec="libx265",
        crf=18,
    ),
    UiPreset(
        key="compressed",
        label_en="Compressed source",
        label_es="Fuente comprimida",
        engine=ENGINE_AUTO,
        model="realesr-animevideov3",
        scale=SCALE_AUTO,
        denoise="medium",
        deband=True,
        deinterlace="off",
        codec="libx265",
        crf=19,
    ),
    UiPreset(
        key="dvd",
        label_en="DVD",
        label_es="DVD",
        engine=ENGINE_AUTO,
        model="realesr-animevideov3",
        scale=SCALE_AUTO,
        denoise="light",
        deband=True,
        deinterlace="auto",
        codec="libx265",
        crf=20,
    ),
    UiPreset(
        key="fast",
        label_en="Fast",
        label_es="Rápido",
        engine="lanczos",
        model="realesr-animevideov3",
        scale=SCALE_AUTO,
        denoise="off",
        deband=False,
        deinterlace="off",
        codec="libx264",
        crf=22,
    ),
)

PRESETS_BY_KEY: dict[str, UiPreset] = {preset.key: preset for preset in UI_PRESETS}

TARGET_RESOLUTIONS: tuple[tuple[str, int], ...] = (
    ("720p", 720),
    ("1080p", 1080),
    ("1440p", 1440),
    ("4K", 2160),
)


def recommended_preset(info: MediaInfo) -> str:
    """Pick the most suitable preset key for a probed media file."""
    if info.scan_type in {ScanType.INTERLACED, ScanType.TELECINED}:
        return "dvd"
    if is_heavily_compressed(info.height, info.bitrate_kbps):
        return "compressed"
    return "clean"


def source_verdict(info: MediaInfo, *, lang: str = "en") -> str:
    """Short human-readable chip describing the loaded source."""
    bitrate = f", {info.bitrate_kbps} kb/s" if info.bitrate_kbps is not None else ""
    if info.scan_type in {ScanType.INTERLACED, ScanType.TELECINED}:
        kind = "DVD / entrelazado" if lang == "es" else "DVD / interlaced"
    elif is_heavily_compressed(info.height, info.bitrate_kbps):
        kind = "Web rip comprimido" if lang == "es" else "Compressed web rip"
    else:
        kind = "Fuente limpia" if lang == "es" else "Clean source"
    return f"{kind}, {info.height}p{bitrate}"
