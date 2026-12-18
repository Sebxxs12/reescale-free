"""Pure aspect-ratio and target-resolution calculations."""

from __future__ import annotations


def auto_model_scale(
    source_height: int,
    target_height: int,
    supported: tuple[int, ...] = (2, 3, 4),
) -> int:
    """Smallest model factor whose output is at least ``target_height`` tall.

    Running the model past the target and shrinking with Lanczos keeps more detail
    than stretching a smaller AI result afterwards, and an exact fit (360p x3 = 1080p)
    needs no extra resize at all. If even the largest factor falls short, use it.
    """
    if source_height <= 0 or target_height <= 0:
        raise ValueError("source and target heights must be positive")
    if not supported:
        raise ValueError("at least one supported scale is required")
    ordered = sorted(supported)
    for scale in ordered:
        if source_height * scale >= target_height:
            return scale
    return ordered[-1]


def target_dimensions(
    width: int,
    height: int,
    sar: tuple[int, int],
    target_height: int = 1080,
) -> tuple[int, int]:
    """Fit a frame to ``target_height`` while preserving its display aspect ratio."""
    sar_num, sar_den = sar
    if width <= 0 or height <= 0:
        raise ValueError("source width and height must be positive")
    if sar_num <= 0 or sar_den <= 0:
        raise ValueError("sample aspect ratio values must be positive")
    if target_height <= 0 or target_height % 2:
        raise ValueError("target height must be a positive even number")

    width_numerator = width * sar_num * target_height
    width_denominator = height * sar_den
    even_width = 2 * ((width_numerator + width_denominator) // (2 * width_denominator))
    return max(2, even_width), target_height
