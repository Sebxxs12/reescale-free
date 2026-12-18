"""Pure pre-processing and post-upscale filter selection."""

from __future__ import annotations

from collections.abc import Collection
from fractions import Fraction
from math import isfinite

from .models import ScanType

DEINTERLACE_MODES = frozenset({"auto", "off", "force"})
DENOISE_LEVELS = frozenset({"off", "light", "medium", "strong", "auto"})
COLOR_MATRIX_MODES = frozenset({"auto", "bt601", "bt709"})
SD_COLOR_HEIGHT_PX = 576
_BT601_TAGS = frozenset({"bt601", "smpte170m", "bt470bg", "bt470m", "fcc"})

DENOISE_FILTER = "hqdn3d=1.5:1.5:6:6"
DEBLOCK_WEAK = "deblock=filter=weak:block=4"
DEBLOCK_STRONG = "deblock=filter=strong:block=4"
HQDN3D_MEDIUM = "hqdn3d=3.0:2.0:6:4.5"
NLMEANS_STRONG = "nlmeans=s=2.0:p=7:r=11"
BM3D_STRONG = "bm3d=sigma=3:block=8:bstep=4:group=1:estim=basic"

DEBAND_FILTER = "deband=1thr=0.02:2thr=0.02:3thr=0.02:range=16"
GRADFUN_FILTER = "gradfun=strength=1.2:radius=16"
BWDIF_FILTER = "bwdif=mode=send_field"

COMPRESSED_BITRATE_KBPS = 400
COMPRESSED_HEIGHT_PX = 480


def normalize_denoise(value: bool | str) -> str:
    """Normalize legacy boolean flags and string levels into a canonical denoise level."""
    if isinstance(value, bool):
        return "light" if value else "off"
    normalized = value.strip().lower()
    if normalized not in DENOISE_LEVELS:
        allowed = ", ".join(sorted(DENOISE_LEVELS))
        raise ValueError(f"denoise must be one of: {allowed}")
    return normalized


def is_heavily_compressed(height: int, bitrate_kbps: int | None) -> bool:
    """Heuristic for low-bitrate or SD web rips that benefit from deblock+denoise."""
    if bitrate_kbps is not None and bitrate_kbps < COMPRESSED_BITRATE_KBPS:
        return True
    return height <= COMPRESSED_HEIGHT_PX


def resolve_denoise_level(
    denoise: bool | str,
    *,
    height: int,
    bitrate_kbps: int | None,
) -> tuple[str, bool, str | None]:
    """Resolve ``denoise`` (including ``auto``) into ``(level, enable_deband, log_message)``."""
    level = normalize_denoise(denoise)
    if level != "auto":
        return (level, False, None)
    if is_heavily_compressed(height, bitrate_kbps):
        reason = (
            f"{height}p, {bitrate_kbps} kb/s" if bitrate_kbps is not None else f"{height}p source"
        )
        return (
            "medium",
            True,
            f"Pre-filter: auto -> web-anime-compressed (denoise=medium, deband=on for {reason})",
        )
    return ("off", False, None)


def denoise_filters(
    denoise: bool | str,
    *,
    available_filters: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Map a denoise level to its FFmpeg pre-processing filter chain."""
    level = normalize_denoise(denoise)
    if level in {"off", "auto"}:
        return ()
    if level == "light":
        return (DENOISE_FILTER,)
    if level == "medium":
        return (DEBLOCK_WEAK, HQDN3D_MEDIUM)
    # strong: prefer bm3d only when explicitly detected in FFmpeg `-filters`, else nlmeans
    if available_filters is not None and "bm3d" in available_filters:
        return (DEBLOCK_STRONG, BM3D_STRONG)
    return (DEBLOCK_STRONG, NLMEANS_STRONG)


def deband_filter(available_filters: Collection[str] | None = None) -> str:
    """Choose a light post-upscale deband filter (prefer ``deband``, fall back to ``gradfun``)."""
    if available_filters is None or "deband" in available_filters:
        return DEBAND_FILTER
    return GRADFUN_FILTER


def choose_filter_chain(
    scan_type: ScanType,
    deinterlace: str = "auto",
    denoise: bool | str = False,
    *,
    available_filters: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Choose deinterlacing/IVTC and optional denoise filters."""
    if deinterlace not in DEINTERLACE_MODES:
        raise ValueError(f"deinterlace must be one of: {', '.join(sorted(DEINTERLACE_MODES))}")

    filters: list[str] = []
    if deinterlace != "off":
        if scan_type is ScanType.TELECINED:
            filters.extend(("fieldmatch", "decimate"))
        elif scan_type is ScanType.INTERLACED or deinterlace == "force":
            filters.append(BWDIF_FILTER)

    filters.extend(denoise_filters(denoise, available_filters=available_filters))
    return tuple(filters)


def resolve_in_color_matrix(
    mode: str,
    *,
    height: int,
    color_space: str = "unknown",
) -> str:
    """Choose the input colour matrix (``bt601`` or ``bt709``) for YUV conversion.

    Untagged SD video (``height <= 576``) defaults to ``bt601``; HD defaults to ``bt709``.
    """
    normalized = mode.strip().lower()
    if normalized not in COLOR_MATRIX_MODES:
        allowed = ", ".join(sorted(COLOR_MATRIX_MODES))
        raise ValueError(f"color_matrix must be one of: {allowed}")
    if normalized != "auto":
        return normalized
    tag = color_space.strip().lower()
    if tag == "bt709":
        return "bt709"
    if tag in _BT601_TAGS:
        return "bt601"
    return "bt601" if height <= SD_COLOR_HEIGHT_PX else "bt709"


def processed_frame_rate(fps: float, filters: tuple[str, ...]) -> Fraction:
    """Return the exact output rate after the selected temporal filters."""
    if not isfinite(fps) or fps <= 0:
        raise ValueError("frame rate must be positive")
    rate = Fraction(str(fps)).limit_denominator(100_000)
    if BWDIF_FILTER in filters:
        return rate * 2
    if "decimate" in filters:
        return rate * Fraction(4, 5)
    return rate
