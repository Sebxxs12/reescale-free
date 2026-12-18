"""Unit tests for colour matrix conversion and BT.709 tagging (Q8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.ffprobe import parse_ffprobe_json
from reescale_free.domain.filters import resolve_in_color_matrix
from reescale_free.domain.models import JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("mode", "height", "tag", "expected"),
    [
        ("auto", 360, "unknown", "bt601"),
        ("auto", 480, "unknown", "bt601"),
        ("auto", 576, "unknown", "bt601"),
        ("auto", 720, "unknown", "bt709"),
        ("auto", 360, "bt709", "bt709"),
        ("auto", 720, "smpte170m", "bt601"),
        ("auto", 720, "bt470bg", "bt601"),
        ("bt601", 1080, "bt709", "bt601"),
        ("bt709", 360, "smpte170m", "bt709"),
    ],
)
def test_resolve_in_color_matrix(mode: str, height: int, tag: str, expected: str) -> None:
    assert resolve_in_color_matrix(mode, height=height, color_space=tag) == expected


def test_ffprobe_reads_color_tags() -> None:
    payload = (
        '{"streams": [{"index": 0, "codec_type": "video", "codec_name": "h264", '
        '"width": 640, "height": 360, "avg_frame_rate": "30/1", "pix_fmt": "yuv420p", '
        '"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709"}], '
        '"format": {"duration": "10.0"}}'
    )
    info = parse_ffprobe_json(Path("a.mp4"), payload)
    assert info.color_space == "bt709"
    assert info.color_primaries == "bt709"
    assert info.color_transfer == "bt709"


def test_ffmpeg_command_tags_bt709_and_converts_untagged_sd() -> None:
    media = MediaInfo(
        path=Path("sd.mp4"),
        width=640,
        height=360,
        fps=30.0,
        duration_s=5.0,
        codec="h264",
        pix_fmt="yuv420p",
        scan_type=ScanType.PROGRESSIVE,
    )
    cmd = FFmpegCommandBuilder("ffmpeg").build(
        Path("sd.mp4"),
        Path("out.mkv"),
        media,
        JobSettings(engine="lanczos", color_matrix="auto"),
        force=True,
    )
    vf = cmd[cmd.index("-vf") + 1]
    assert "in_color_matrix=bt601:out_color_matrix=bt709" in vf
    assert cmd[cmd.index("-colorspace") + 1] == "bt709"
    assert cmd[cmd.index("-color_primaries") + 1] == "bt709"
    assert cmd[cmd.index("-color_trc") + 1] == "bt709"
