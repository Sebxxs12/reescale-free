"""FFmpeg integration tests for `reescale-free lab` (Q4)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from reescale_free.adapters.realesrgan import png_size
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.cli import main

pytestmark = pytest.mark.integration


def test_lab_cli_produces_comparison_png_and_split_html(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ffmpeg = PathToolLocator().which("ffmpeg")
    assert ffmpeg is not None
    source = tmp_path / "sample360.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=30:duration=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )

    out_dir = tmp_path / "lab_out"
    code = main(
        [
            "lab",
            str(source),
            "--at",
            "2.0",
            "--crop",
            "160x90+240+100",
            "--variants",
            "lanczos",
            "--clip-seconds",
            "2.0",
            "--target",
            "720",
            "--zoom",
            "1",
            "-o",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err

    source_png = out_dir / "source.png"
    lanczos_png = out_dir / "lanczos.png"
    comparison_png = out_dir / "comparison.png"
    index_html = out_dir / "index.html"

    assert source_png.is_file()
    assert lanczos_png.is_file()
    assert comparison_png.is_file()
    assert index_html.is_file()

    # 160x90 on 640x360 scaled to 720p (2x) -> 320x180 panels; 2 columns side-by-side + 32px banner
    assert png_size(source_png.read_bytes()) == (320, 180)
    assert png_size(lanczos_png.read_bytes()) == (320, 180)
    assert png_size(comparison_png.read_bytes()) == (640, 212)
    assert "lanczos.png" in index_html.read_text(encoding="utf-8")
