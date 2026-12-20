"""Unit tests for perceptual frame deduplication and NVENC GPU encoding."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.config.profiles import resolve_settings
from reescale_free.domain.dedup import (
    THUMB_BYTES,
    group_unique_indices,
    is_duplicate_thumbnail,
)
from reescale_free.domain.models import JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.unit


def test_perceptual_dedup_skips_compression_noise_but_preserves_eye_blink() -> None:
    base = bytes([100] * THUMB_BYTES)
    # 1-level compression jitter across half the pixels -> MAD = 0.5, MAX = 1 -> duplicate!
    noisy = bytes([101 if i % 2 == 0 else 100 for i in range(THUMB_BYTES)])
    assert is_duplicate_thumbnail(base, noisy, mad_threshold=0.8) is True

    # Localized eye blink: only 2 pixels change by +30 -> MAD = 0.1, MAX = 30 -> NOT duplicate!
    blink = bytearray(base)
    blink[120] = 130
    blink[121] = 130
    assert is_duplicate_thumbnail(base, bytes(blink), mad_threshold=0.8) is False

    # Threshold 0.0 enforces exact byte match
    assert is_duplicate_thumbnail(base, noisy, mad_threshold=0.0) is False
    assert is_duplicate_thumbnail(base, base, mad_threshold=0.0) is True


def test_group_unique_indices_collapses_runs_of_duplicate_frames() -> None:
    a = bytes([50] * THUMB_BYTES)
    a_jitter = bytes([51 if i % 4 == 0 else 50 for i in range(THUMB_BYTES)])
    b = bytes([120] * THUMB_BYTES)
    b_jitter = bytes([119 if i % 4 == 0 else 120 for i in range(THUMB_BYTES)])
    assert group_unique_indices([a, a_jitter, a, b, b_jitter], mad_threshold=0.8) == [
        0,
        0,
        0,
        3,
        3,
    ]


def test_hevc_nvenc_and_h264_nvenc_commands_and_profiles() -> None:
    media = MediaInfo(
        path=Path("ep.mp4"),
        width=640,
        height=480,
        fps=23.976,
        duration_s=10.0,
        codec="h264",
        pix_fmt="yuv420p",
        scan_type=ScanType.PROGRESSIVE,
    )
    builder = FFmpegCommandBuilder("ffmpeg")

    hevc_cmd = builder.build_encode_chunk(
        Path("f_%08d.jpg"),
        Path("chunk_00000.mkv"),
        media,
        JobSettings(codec="hevc_nvenc", crf=21),
        Fraction(24000, 1001),
    )
    assert hevc_cmd[hevc_cmd.index("-c:v") + 1] == "hevc_nvenc"
    assert hevc_cmd[hevc_cmd.index("-pix_fmt") + 1] == "p010le"
    assert hevc_cmd[hevc_cmd.index("-cq") + 1] == "21"
    assert "-crf" not in hevc_cmd

    h264_cmd = builder.build_encode_chunk(
        Path("f_%08d.jpg"),
        Path("chunk_00000.mkv"),
        media,
        JobSettings(codec="h264_nvenc", crf=22),
        Fraction(24000, 1001),
    )
    assert h264_cmd[h264_cmd.index("-c:v") + 1] == "h264_nvenc"
    assert h264_cmd[h264_cmd.index("-pix_fmt") + 1] == "yuv420p"

    # Profile validation accepts NVENC codecs
    resolved = resolve_settings({"codec": "hevc_nvenc"})
    assert resolved.codec == "hevc_nvenc"
