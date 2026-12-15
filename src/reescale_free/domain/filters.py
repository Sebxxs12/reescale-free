"""Pure pre-processing filter selection based on scan type and job settings."""

from __future__ import annotations

from .models import ScanType

DEINTERLACE_MODES = frozenset({"auto", "off", "force"})
DENOISE_FILTER = "hqdn3d=1.5:1.5:6:6"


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
            filters.append("bwdif")

    if denoise:
        filters.append(DENOISE_FILTER)
    return tuple(filters)
