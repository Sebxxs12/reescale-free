"""Phase 1: `reescale-free doctor` end to end."""

from pathlib import Path

import pytest

from reescale_free.cli import REALESRGAN_ENV, main


@pytest.mark.unit
def test_missing_tools_exit_code_1_with_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))  # an empty directory: nothing is installed
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))  # hide the WinGet FFmpeg fallback
    monkeypatch.delenv(REALESRGAN_ENV, raising=False)
    assert main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "Hints:" in out
    assert "Install FFmpeg" in out


@pytest.mark.unit
def test_doctor_help_documents_realesrgan_option(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["doctor", "--help"])
    assert exc.value.code == 0
    assert "--realesrgan-path" in capsys.readouterr().out


@pytest.mark.integration
def test_doctor_on_real_ffmpeg(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["doctor"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "ffmpeg" in out
    assert "ffprobe" in out
    assert "encoder libx265" in out
    assert "All required checks passed" in out


@pytest.mark.integration
def test_doctor_reads_realesrgan_path_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from reescale_free.domain.tooling import REQUIRED_MODEL_FILES

    fake_bin = tmp_path / "realesrgan-ncnn-vulkan.exe"
    fake_bin.write_bytes(b"")
    fake_bin.chmod(0o755)
    models = tmp_path / "models"
    models.mkdir()
    for name in REQUIRED_MODEL_FILES:
        (models / name).write_bytes(b"x")

    monkeypatch.setenv(REALESRGAN_ENV, str(fake_bin))
    assert main(["doctor", "--no-gpu-test"]) == 0
    lines = capsys.readouterr().out.splitlines()
    realesrgan_line = next(ln for ln in lines if ln.startswith("realesrgan "))
    models_line = next(ln for ln in lines if ln.startswith("realesrgan models"))
    assert "OK" in realesrgan_line
    assert "OK" in models_line
