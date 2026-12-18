"""Unit tests for compressed-source denoise/deblock pre-filtering and deband (Q5)."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder, detect_ffmpeg_filters
from reescale_free.adapters.ffprobe import parse_ffprobe_json
from reescale_free.app.upscale import upscale_lanczos
from reescale_free.config.profiles import resolve_settings
from reescale_free.domain.filters import (
    BM3D_STRONG,
    DEBAND_FILTER,
    DEBLOCK_STRONG,
    DEBLOCK_WEAK,
    DENOISE_FILTER,
    GRADFUN_FILTER,
    HQDN3D_MEDIUM,
    NLMEANS_STRONG,
    choose_filter_chain,
    deband_filter,
    denoise_filters,
    is_heavily_compressed,
    normalize_denoise,
    resolve_denoise_level,
)
from reescale_free.domain.models import CommandResult, JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.unit


def test_normalize_denoise_handles_bool_and_levels() -> None:
    assert normalize_denoise(False) == "off"
    assert normalize_denoise(True) == "light"
    for level in ("off", "light", "medium", "strong", "auto"):
        assert normalize_denoise(level) == level
    with pytest.raises(ValueError, match="denoise must be one of"):
        normalize_denoise("ultra")


def test_denoise_filter_chains_per_level_and_bm3d_detection() -> None:
    assert denoise_filters("off") == ()
    assert denoise_filters("light") == (DENOISE_FILTER,)
    assert denoise_filters("medium") == (DEBLOCK_WEAK, HQDN3D_MEDIUM)
    assert denoise_filters("strong") == (DEBLOCK_STRONG, NLMEANS_STRONG)
    assert denoise_filters("strong", available_filters={"hqdn3d", "nlmeans"}) == (
        DEBLOCK_STRONG,
        NLMEANS_STRONG,
    )
    assert denoise_filters("strong", available_filters={"bm3d", "deblock"}) == (
        DEBLOCK_STRONG,
        BM3D_STRONG,
    )


def test_deband_filter_prefers_deband_and_falls_back_to_gradfun() -> None:
    assert deband_filter(None) == DEBAND_FILTER
    assert deband_filter({"deband", "gradfun"}) == DEBAND_FILTER
    assert deband_filter({"gradfun"}) == GRADFUN_FILTER


def test_compressed_source_heuristic_and_auto_resolution() -> None:
    assert is_heavily_compressed(360, 139) is True
    assert is_heavily_compressed(480, 1500) is True
    assert is_heavily_compressed(720, 350) is True
    assert is_heavily_compressed(720, 2000) is False
    assert is_heavily_compressed(1080, None) is False

    level, deband, note = resolve_denoise_level("auto", height=360, bitrate_kbps=139)
    assert level == "medium"
    assert deband is True
    assert note is not None and "web-anime-compressed" in note and "139 kb/s" in note

    level_clean, deband_clean, note_clean = resolve_denoise_level(
        "auto", height=720, bitrate_kbps=2500
    )
    assert level_clean == "off"
    assert deband_clean is False
    assert note_clean is None


def test_web_anime_compressed_profile_resolves_denoise_and_deband() -> None:
    settings = resolve_settings({}, profile="web-anime-compressed")
    assert settings.denoise == "medium"
    assert settings.deband is True
    assert settings.deinterlace == "off"
    assert settings.crf == 19


def test_command_builder_places_denoise_before_extract_and_deband_before_encode() -> None:
    media = MediaInfo(
        path=Path("ep.mp4"),
        width=640,
        height=360,
        fps=30.0,
        duration_s=10.0,
        codec="h264",
        pix_fmt="yuv420p",
        scan_type=ScanType.PROGRESSIVE,
        bitrate_kbps=139,
    )
    settings = JobSettings(engine="realesrgan", denoise="medium", deband=True)
    builder = FFmpegCommandBuilder("ffmpeg", available_filters={"deband", "deblock", "hqdn3d"})

    extract = builder.build_extract_frames(
        Path("ep.mp4"), Path("frames/f_%08d.png"), media, settings
    )
    extract_vf = extract[extract.index("-vf") + 1]
    assert DEBLOCK_WEAK in extract_vf
    assert HQDN3D_MEDIUM in extract_vf
    assert "deband" not in extract_vf

    encode = builder.build_from_frames(
        Path("frames/f_%08d.png"),
        Path("ep.mp4"),
        Path("out.mkv"),
        media,
        settings,
        Fraction(30, 1),
        force=True,
    )
    encode_vf = encode[encode.index("-vf") + 1]
    assert encode_vf.endswith(DEBAND_FILTER)
    assert "scale=1920:1080:flags=lanczos:out_color_matrix=bt709,setsar=1," in encode_vf


def test_ffprobe_parses_video_bitrate_kbps() -> None:
    payload = (
        '{"streams": [{"index": 0, "codec_type": "video", "codec_name": "h264", '
        '"width": 640, "height": 360, "avg_frame_rate": "30/1", "pix_fmt": "yuv420p", '
        '"bit_rate": "139000"}], "format": {"duration": "120.0"}}'
    )
    info = parse_ffprobe_json(Path("clip.mp4"), payload)
    assert info.bitrate_kbps == 139


def test_choose_filter_chain_combines_deinterlace_and_medium_denoise() -> None:
    chain = choose_filter_chain(ScanType.INTERLACED, deinterlace="auto", denoise="medium")
    assert chain == ("bwdif=mode=send_field", DEBLOCK_WEAK, HQDN3D_MEDIUM)


def test_detect_ffmpeg_filters_parses_bm3d_and_deband() -> None:
    class _Runner:
        def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
            out = " TS bm3d              V->V  Denoise\n .. deband            V->V  Deband\n"
            return CommandResult(tuple(args), 0, out, "")

    found = detect_ffmpeg_filters(_Runner(), "ffmpeg")
    assert {"bm3d", "deband"} <= found


def test_upscale_lanczos_auto_denoise_logs_compressed_choice(tmp_path: Path) -> None:
    src = tmp_path / "in.mp4"
    src.write_bytes(b"video")
    out = tmp_path / "out.mkv"
    logs: list[str] = []

    class _Reader:
        def read(self, path: Path) -> MediaInfo:
            return MediaInfo(
                path=path,
                width=640,
                height=360,
                fps=30.0,
                duration_s=5.0,
                codec="h264",
                pix_fmt="yuv420p",
                bitrate_kbps=139,
            )

    class _Detector:
        def detect(self, path: Path, *, field_order: str) -> ScanType:
            return ScanType.PROGRESSIVE

    class _Runner:
        def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
            return CommandResult(tuple(args), 0)

    cmd = upscale_lanczos(
        src,
        out,
        JobSettings(engine="lanczos", denoise="auto"),
        reader=_Reader(),
        scan_detector=_Detector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        runner=_Runner(),
        dry_run=True,
        log=logs.append,
    )
    vf = cmd[cmd.index("-vf") + 1]
    assert DEBLOCK_WEAK in vf and HQDN3D_MEDIUM in vf and DEBAND_FILTER in vf
    assert any("web-anime-compressed" in line for line in logs)
