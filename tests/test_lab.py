"""Unit tests for the synchronized A/B comparison lab and AI preview mode (Q4)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder, FFmpegLabImageBuilder
from reescale_free.adapters.realesrgan import png_size
from reescale_free.app.lab import LabError, run_lab
from reescale_free.app.upscale import upscale_realesrgan
from reescale_free.domain.lab import (
    CropRegion,
    clip_window,
    default_crop,
    parse_crop,
    parse_variants,
    render_lab_html,
    render_label_png,
    scale_crop,
    validate_crop,
)
from reescale_free.domain.models import CommandResult, JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.unit


def test_parse_crop_and_validation() -> None:
    crop = parse_crop("160x90+240+100")
    assert crop == CropRegion(160, 90, 240, 100)
    assert crop.as_ffmpeg_filter() == "crop=160:90:240:100"
    assert validate_crop(crop, 640, 360) == crop

    with pytest.raises(ValueError, match="WxH\\+X\\+Y"):
        parse_crop("160x90")
    with pytest.raises(ValueError, match="exceeds"):
        validate_crop(CropRegion(200, 90, 500, 0), 640, 360)


def test_default_crop_and_scale_crop() -> None:
    crop = default_crop(640, 360)
    assert crop == CropRegion(160, 90, 240, 135)
    scaled = scale_crop(CropRegion(160, 90, 240, 100), 640, 360, 1920, 1080)
    assert scaled == CropRegion(480, 270, 720, 300)


def test_parse_variants_deduplicates_and_rejects_unknown() -> None:
    variants = parse_variants("lanczos, animevideov3, x4plus-anime, lanczos")
    assert [v.name for v in variants] == ["lanczos", "animevideov3", "x4plus-anime"]
    assert variants[0].engine == "lanczos"
    assert variants[1].model == "realesr-animevideov3"
    assert variants[2].model == "realesrgan-x4plus-anime"
    assert variants[2].scale == 4

    with pytest.raises(ValueError, match="unknown variant"):
        parse_variants("lanczos,bogus")


def test_clip_window_centers_around_timestamp_and_clamps() -> None:
    assert clip_window(13.0, 3.0, 60.0) == (11.5, 3.0, 1.5)
    assert clip_window(0.5, 3.0, 60.0) == (0.0, 3.0, 0.5)
    assert clip_window(59.5, 3.0, 60.0) == (57.0, 3.0, 2.5)
    assert clip_window(2.0, 5.0, 2.0) == (0.0, 2.0, 1.95)


def test_render_label_png_produces_valid_png_with_requested_size() -> None:
    data = render_label_png("x4plus-anime", 320, 32)
    assert png_size(data) == (320, 32)


def test_render_lab_html_contains_variants_and_split_slider() -> None:
    page = render_lab_html(
        "Test Lab",
        "Crop: 160x90+240+100",
        [
            ("source", "source.png"),
            ("lanczos", "lanczos.png"),
            ("animevideov3", "animevideov3.png"),
        ],
    )
    assert 'id="split"' in page
    assert "image-rendering: pixelated" in page
    assert "source.png" in page
    assert "animevideov3.png" in page


def test_lab_image_builder_uses_nearest_neighbour_and_vstack_hstack() -> None:
    builder = FFmpegLabImageBuilder("ffmpeg")
    cmd = builder.build_extract_crop(
        Path("in.mp4"),
        13.0,
        CropRegion(160, 90, 240, 100),
        (960, 540),
        Path("lab/source.png"),
    )
    assert "-ss" in cmd and cmd[cmd.index("-ss") + 1] == "13"
    vf = cmd[cmd.index("-vf") + 1]
    assert "crop=160:90:240:100" in vf
    assert "scale=960:540:flags=neighbor" in vf

    compose = builder.build_compose_comparison(
        [(Path("l0.png"), Path("p0.png")), (Path("l1.png"), Path("p1.png"))],
        Path("lab/comparison.png"),
    )
    fc = compose[compose.index("-filter_complex") + 1]
    assert "vstack=inputs=2[col0]" in fc
    assert "vstack=inputs=2[col1]" in fc
    assert "[col0][col1]hstack=inputs=2[out]" in fc


class _FakeReader:
    def read(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path,
            width=640,
            height=360,
            fps=30.0,
            duration_s=30.0,
            codec="h264",
            pix_fmt="yuv420p",
        )


class _FakeScanDetector:
    def detect(self, path: Path, *, field_order: str) -> ScanType:
        return ScanType.PROGRESSIVE


class _FakeLabRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(cmd)
        if "-fps_mode" in cmd:
            pattern = Path(cmd[-1])
            frame_count = 30
            if "-vf" in cmd:
                vf = cmd[cmd.index("-vf") + 1]
                match = re.search(r"trim=start_frame=(\d+):end_frame=(\d+)", vf)
                if match:
                    frame_count = int(match.group(2)) - int(match.group(1))
            for i in range(frame_count):
                (pattern.parent / f"frame_{i:08d}.png").write_bytes(b"frame")
        else:
            out = Path(cmd[-1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"out")
        return CommandResult(cmd, 0)


class _FakeEngine:
    name = "realesrgan"

    def __init__(self) -> None:
        self.models: list[str] = []

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        return ("fake-realesrgan", "-n", settings.model, "-s", str(settings.scale))

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        self.models.append(settings.model)
        for frame in sorted(src.glob("frame_*.png")):
            (dst / frame.name).write_bytes(b"upscaled")


def test_upscale_realesrgan_supports_preview_slice(tmp_path: Path) -> None:
    source = tmp_path / "in.mp4"
    source.write_bytes(b"video")
    output = tmp_path / "preview.mkv"
    runner = _FakeLabRunner()
    engine = _FakeEngine()

    commands = upscale_realesrgan(
        source,
        output,
        JobSettings(target_height=1080, engine="realesrgan", scale=0),
        reader=_FakeReader(),
        scan_detector=_FakeScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        engine=engine,
        runner=runner,
        preview_start=10.0,
        preview_seconds=2.0,
    )
    assert len(commands) == 1
    extract_cmd = runner.calls[0]
    assert "-ss" in extract_cmd and extract_cmd[extract_cmd.index("-ss") + 1] == "10"
    vf = extract_cmd[extract_cmd.index("-vf") + 1]
    assert "trim=start_frame=0:end_frame=60" in vf
    encode_cmd = commands[0]
    assert "-shortest" in encode_cmd
    assert "-t" in encode_cmd and encode_cmd[encode_cmd.index("-t") + 1] == "2"


def test_run_lab_generates_panels_comparison_and_html(tmp_path: Path) -> None:
    source = tmp_path / "ep.mp4"
    source.write_bytes(b"video")
    out_dir = tmp_path / "lab"
    runner = _FakeLabRunner()
    engine = _FakeEngine()

    result = run_lab(
        source,
        out_dir,
        at=13.0,
        variants=parse_variants("lanczos,animevideov3,x4plus-anime"),
        reader=_FakeReader(),
        scan_detector=_FakeScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        lab_builder=FFmpegLabImageBuilder("ffmpeg"),
        runner=runner,
        engine=engine,
        crop=CropRegion(160, 90, 240, 100),
        clip_seconds=3.0,
        target_height=1080,
        zoom=2,
    )
    assert result.comparison_png.is_file()
    assert result.html_path.is_file()
    assert [name for name, _ in result.panel_paths] == [
        "source",
        "lanczos",
        "animevideov3",
        "x4plus-anime",
    ]
    assert engine.models == ["realesr-animevideov3", "realesrgan-x4plus-anime"]
    assert not (out_dir / ".lab_work").exists()
    html_text = result.html_path.read_text(encoding="utf-8")
    assert "x4plus-anime.png" in html_text


def test_run_lab_errors_when_ai_variant_requested_without_engine(tmp_path: Path) -> None:
    source = tmp_path / "ep.mp4"
    source.write_bytes(b"video")
    with pytest.raises(LabError, match="realesrgan-ncnn-vulkan"):
        run_lab(
            source,
            tmp_path / "lab",
            at=1.0,
            variants=parse_variants("lanczos,animevideov3"),
            reader=_FakeReader(),
            scan_detector=_FakeScanDetector(),
            command_builder=FFmpegCommandBuilder("ffmpeg"),
            lab_builder=FFmpegLabImageBuilder("ffmpeg"),
            runner=_FakeLabRunner(),
            engine=None,
        )
