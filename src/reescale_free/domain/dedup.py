"""Pure perceptual duplicate-frame grouping for anime upscaling speedup (Q7)."""

from __future__ import annotations

from collections.abc import Sequence

THUMB_WIDTH = 32
THUMB_HEIGHT = 18
THUMB_BYTES = THUMB_WIDTH * THUMB_HEIGHT


def is_duplicate_thumbnail(
    prev: bytes,
    cur: bytes,
    *,
    mad_threshold: float = 0.8,
) -> bool:
    """Return True if ``cur`` is perceptually identical to ``prev`` (32x18 grayscale).

    Uses a conservative dual criterion so subtle localized anime motion (eye blinks,
    lip flap) is never dropped:
    1. Mean absolute difference across all 576 pixels <= ``mad_threshold`` (0..255).
    2. Maximum single-pixel difference <= ``max(8, mad_threshold * 15)``.
    """
    if len(prev) != len(cur) or not prev:
        return False
    if mad_threshold <= 0.0:
        return prev == cur
    max_allowed = max(8.0, mad_threshold * 15.0)
    total_diff = 0
    for a, b in zip(prev, cur, strict=True):
        diff = a - b if a >= b else b - a
        if diff > max_allowed:
            return False
        total_diff += diff
    return (total_diff / len(prev)) <= mad_threshold


def group_unique_indices(
    thumbs: Sequence[bytes],
    *,
    mad_threshold: float = 0.8,
) -> list[int]:
    """Map each frame index to its representative unique frame index (0-based)."""
    if not thumbs:
        return []
    mapping = [0]
    ref_idx = 0
    ref_thumb = thumbs[0]
    for idx in range(1, len(thumbs)):
        cur = thumbs[idx]
        if is_duplicate_thumbnail(ref_thumb, cur, mad_threshold=mad_threshold):
            mapping.append(ref_idx)
        else:
            ref_idx = idx
            ref_thumb = cur
            mapping.append(idx)
    return mapping
