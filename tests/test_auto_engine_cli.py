"""CLI defaults end to end (needs FFmpeg; the Real-ESRGAN binary is a stub, dry-run only)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from reescale_free.cli import main

pytestmark = pytest.mark.integration


@pytest.mark.skipif(sys.platform.startswith("win"), reason="uses a POSIX shell stub as the binary")
def test_cli_defaults_run_the_ai_engine_with_an_exact_fit_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "in360.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)],
        check=True,
    )  # fmt: skip
    stub = tmp_path / "fake-realesrgan"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)

    code = main(
        ["upscale", str(source), "-o", str(tmp_path / "out.mkv"), "--realesrgan-path", str(stub),
         "--dry-run"]
    )  # fmt: skip
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert "auto -> Real-ESRGAN" in captured.err
    assert "Scale: auto -> 3x" in captured.err
    assert " -n realesr-animevideov3 -s 3 " in captured.out


def test_cli_default_without_the_binary_warns_and_uses_lanczos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)],
        check=True,
    )  # fmt: skip
    monkeypatch.delenv("REESCALE_REALESRGAN", raising=False)
    # Expose only ffmpeg and ffprobe, so Real-ESRGAN cannot be found on PATH.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("ffmpeg", "ffprobe"):
        try:
            (bin_dir / name).symlink_to(shutil.which(name) or name)
        except OSError:  # Windows without the symlink privilege
            pytest.skip("creating symlinks is not permitted on this machine")
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))  # hide the WinGet FFmpeg fallback

    assert main(["upscale", str(source), "-o", str(tmp_path / "o.mkv"), "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert captured.err.startswith("WARNING")
    assert "scale=1920:1080:flags=lanczos" in captured.out
