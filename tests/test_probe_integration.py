"""Phase 2 acceptance tests that exercise real FFmpeg and ffprobe binaries."""

from __future__ import annotations

from pathlib import Path

import pytest

from reescale_free.adapters.ffprobe import FFprobeAdapter
from reescale_free.adapters.idet import FFmpegIdetAdapter
from reescale_free.adapters.runner import SubprocessRunner
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.app.probe import probe_media
from reescale_free.domain.models import MediaInfo, ScanType, StreamKind

pytestmark = pytest.mark.integration


def _make_clip(tmp_path: Path, *, interlaced: bool) -> Path:
    locator = PathToolLocator()
    ffmpeg = locator.which("ffmpeg")
    assert ffmpeg is not None, "integration tests require ffmpeg on PATH"
    output = tmp_path / ("interlaced.mkv" if interlaced else "progressive.mkv")
    if interlaced:
        source = "testsrc2=size=320x240:rate=50:duration=2"
        filters = ("-vf", "tinterlace=mode=interleave_top")
        encoder = ("-c:v", "mpeg2video", "-flags", "+ildct+ilme")
    else:
        source = "testsrc=size=320x240:rate=24:duration=2"
        filters = ()
        encoder = ("-c:v", "ffv1", "-pix_fmt", "yuv420p")
    args = (
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        source,
        *filters,
        *encoder,
        str(output),
    )
    result = SubprocessRunner().run(args, timeout=30)
    assert result.ok, result.stderr
    return output


def _probe(path: Path) -> MediaInfo:
    locator = PathToolLocator()
    ffprobe = locator.which("ffprobe")
    ffmpeg = locator.which("ffmpeg")
    assert ffprobe is not None and ffmpeg is not None
    runner = SubprocessRunner()
    return probe_media(
        path,
        FFprobeAdapter(runner, ffprobe),
        FFmpegIdetAdapter(runner, ffmpeg),
    )


def test_probe_reads_metadata_from_synthetic_progressive_clip(tmp_path: Path) -> None:
    path = _make_clip(tmp_path, interlaced=False)
    info = _probe(path)
    assert (info.width, info.height) == (320, 240)
    assert info.fps == pytest.approx(24.0)
    assert info.duration_s == pytest.approx(2.0, abs=0.1)
    assert info.pix_fmt == "yuv420p"
    assert info.scan_type is ScanType.PROGRESSIVE


def test_probe_detects_synthetic_interlaced_clip(tmp_path: Path) -> None:
    path = _make_clip(tmp_path, interlaced=True)
    info = _probe(path)
    assert info.scan_type is ScanType.INTERLACED
    assert info.field_order in {"tt", "tb", "bb", "bt"}
    assert any(stream.kind is StreamKind.VIDEO for stream in info.streams)
