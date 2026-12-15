"""Pure pre-processing filter selection based on scan type and job settings."""

from __future__ import annotations

from fractions import Fraction
from math import isfinite

from .models import ScanType

DEINTERLACE_MODES = frozenset({"auto", "off", "force"})
DENOISE_FILTER = "hqdn3d=1.5:1.5:6:6"
BWDIF_FILTER = "bwdif=mode=send_field"


def choose_filter_chain(
    scan_type: ScanType,
    deinterlace: str = "auto",
    denoise: bool = False,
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

    if denoise:
        filters.append(DENOISE_FILTER)
    return tuple(filters)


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
