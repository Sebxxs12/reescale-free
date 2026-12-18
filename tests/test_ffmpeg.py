"""Unit tests for FFmpeg's baseline encoding command builder."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder, FFmpegCommandError
from reescale_free.domain.models import JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.unit


def _media_info(
    width: int = 720,
    height: int = 480,
    sar: tuple[int, int] = (8, 9),
) -> MediaInfo:
    return MediaInfo(
        path=Path("input.mkv"),
        width=width,
        height=height,
        fps=23.976,
        duration_s=60.0,
        codec="mpeg2video",
        pix_fmt="yuv420p",
        sar=sar,
    )


def test_command_scales_anamorphic_dvd_and_preserves_streams() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build(
        Path("input file.mkv"),
        Path("output file.mkv"),
        _media_info(),
        JobSettings(engine="lanczos"),
    )

    assert command[0] == "ffmpeg"
    assert command[command.index("-i") + 1] == "input file.mkv"
    assert (
        command[command.index("-vf") + 1]
        == "scale=1440:1080:flags=lanczos:in_color_matrix=bt601:out_color_matrix=bt709,"
        "setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert command[command.index("-pix_fmt") + 1] == "yuv420p10le"
    assert command[command.index("-c:v") + 1] == "libx265"
    assert command[command.index("-crf") + 1] == "20"
    assert command[command.index("-map_metadata") + 1] == "0"
    assert command[command.index("-map_chapters") + 1] == "0"
    assert command.count("-map") == 3
    assert command[command.index("-c:a") + 1] == "copy"
    assert command[command.index("-c:s") + 1] == "copy"
    assert "-n" in command
    assert command[-1] == "output file.mkv"


def test_command_uses_x264_crf_and_force_overwrite() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build(
        Path("input.mkv"),
        Path("output.mkv"),
        _media_info(width=1920, height=1080, sar=(1, 1)),
        JobSettings(target_height=720, engine="lanczos", codec="libx264", crf=23),
        force=True,
    )
    assert (
        command[command.index("-vf") + 1]
        == "scale=1280:720:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt709,"
        "setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert command[command.index("-c:v") + 1] == "libx264"
    assert command[command.index("-crf") + 1] == "23"
    assert "-y" in command
    assert "-n" not in command


def test_progressive_auto_command_has_no_preprocessing_filters() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build(
        Path("input.mkv"),
        Path("output.mkv"),
        replace(_media_info(), scan_type=ScanType.PROGRESSIVE),
        JobSettings(engine="lanczos", deinterlace="auto"),
    )
    assert (
        command[command.index("-vf") + 1]
        == "scale=1440:1080:flags=lanczos:in_color_matrix=bt601:out_color_matrix=bt709,"
        "setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )


def test_selected_preprocessing_filters_precede_scaling() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build(
        Path("input.mkv"),
        Path("output.mkv"),
        replace(_media_info(), scan_type=ScanType.INTERLACED),
        JobSettings(engine="lanczos", denoise=True),
    )
    assert command[command.index("-vf") + 1] == (
        "bwdif=mode=send_field,hqdn3d=1.5:1.5:6:6,"
        "scale=1440:1080:flags=lanczos:in_color_matrix=bt601:out_color_matrix=bt709,"
        "setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )


@pytest.mark.parametrize("crf", [-1, 52])
def test_builder_rejects_crf_outside_supported_range(crf: int) -> None:
    with pytest.raises(FFmpegCommandError, match="CRF"):
        FFmpegCommandBuilder("ffmpeg").build(
            Path("input.mkv"),
            Path("output.mkv"),
            _media_info(),
            JobSettings(engine="lanczos", crf=crf),
        )


def test_builder_rejects_unknown_codec() -> None:
    with pytest.raises(FFmpegCommandError, match="codec"):
        FFmpegCommandBuilder("ffmpeg").build(
            Path("input.mkv"),
            Path("output.mkv"),
            _media_info(),
            JobSettings(engine="lanczos", codec="vp9"),
        )


def test_builder_rejects_odd_target_height() -> None:
    with pytest.raises(FFmpegCommandError, match="even"):
        FFmpegCommandBuilder("ffmpeg").build(
            Path("input.mkv"),
            Path("output.mkv"),
            _media_info(),
            JobSettings(target_height=1079, engine="lanczos"),
        )


def test_preview_command_limits_start_and_duration() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build(
        Path("input.mkv"),
        Path("preview.mkv"),
        _media_info(),
        JobSettings(target_height=720, engine="lanczos"),
        preview_start=12.5,
        preview_seconds=5,
    )

    assert command[command.index("-ss") + 1] == "12.5"
    assert command[command.index("-t") + 1] == "5"
    assert command[-1] == "preview.mkv"


def test_extract_command_preserves_frame_rate_and_preprocesses_interlaced_video() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build_extract_frames(
        Path("source.mkv"),
        Path("frames/frame_%08d.png"),
        replace(_media_info(), scan_type=ScanType.INTERLACED),
        JobSettings(engine="realesrgan"),
    )

    assert command[:4] == ("ffmpeg", "-hide_banner", "-nostdin", "-y")
    assert command[command.index("-vf") + 1] == "bwdif=mode=send_field"
    assert command[command.index("-fps_mode") + 1] == "passthrough"
    assert command[-1].endswith("frame_%08d.png")


def test_encode_command_uses_processed_rate_and_original_audio_metadata() -> None:
    command = FFmpegCommandBuilder("ffmpeg").build_from_frames(
        Path("frames/frame_%08d.png"),
        Path("source.mkv"),
        Path("output.mkv"),
        _media_info(),
        JobSettings(target_height=720, engine="realesrgan"),
        Fraction(24000, 1001),
        force=True,
    )

    assert command[command.index("-framerate") + 1] == "24000/1001"
    assert command[command.index("-map_metadata") + 1] == "1"
    assert command[command.index("-map_chapters") + 1] == "1"
    assert command[command.index("-map") + 1] == "0:v:0"
    assert (
        command[command.index("-vf") + 1] == "scale=960:720:flags=lanczos:out_color_matrix=bt709,"
        "setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert command[command.index("-map", command.index("-map") + 1) + 1] == "1:a?"
    assert "-y" in command
