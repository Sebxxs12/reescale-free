"""Pure aspect-ratio and target-resolution calculations."""

from __future__ import annotations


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
