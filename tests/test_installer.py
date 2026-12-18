"""Unit tests for Q3 guided engine installer (fake network, SHA-256, zip-slip guard)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from reescale_free import cli
from reescale_free.adapters.downloader import DownloadError, UrllibFileDownloader
from reescale_free.app.installer import (
    InstallError,
    install_realesrgan,
    safe_extract_zip,
)
from reescale_free.config.engines import REALESRGAN_RELEASES, realesrgan_release_for
from reescale_free.domain.models import EngineRelease

pytestmark = pytest.mark.unit


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


class _FakeDownloader:
    def __init__(self, payload: bytes | None = None, *, error: Exception | None = None) -> None:
        self.payload = payload or b""
        self.error = error
        self.urls: list[str] = []

    def download(
        self,
        url: str,
        destination: Path,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        self.urls.append(url)
        if self.error is not None:
            raise self.error
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.payload)
        if progress is not None:
            progress(len(self.payload), len(self.payload))


def test_pinned_releases_have_https_and_valid_sha256() -> None:
    for platform in ("win32", "linux", "darwin"):
        rel = realesrgan_release_for(platform)
        assert rel == REALESRGAN_RELEASES[platform]
        assert rel.url.startswith("https://")
        assert len(rel.sha256) == 64
        assert rel.size_bytes > 10_000_000
    with pytest.raises(ValueError, match="unsupported platform"):
        realesrgan_release_for("freebsd14")


def test_install_realesrgan_verifies_sha256_and_extracts(tmp_path: Path) -> None:
    payload = _make_zip_bytes(
        {
            "realesrgan-ncnn-vulkan.exe": b"MZ-fake-exe",
            "models/realesr-animevideov3-x2.param": b"param",
            "models/realesr-animevideov3-x2.bin": b"bin",
        }
    )
    release = EngineRelease(
        name="realesrgan-ncnn-vulkan",
        version="v0.2.5.0",
        platform="win32",
        url="https://example.invalid/realesrgan.zip",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        executable_name="realesrgan-ncnn-vulkan.exe",
    )
    dl = _FakeDownloader(payload)
    progress_calls: list[tuple[int, int]] = []

    dest = tmp_path / "realesrgan"
    exe = install_realesrgan(
        release, dest, downloader=dl, progress=lambda d, t: progress_calls.append((d, t))
    )
    assert exe == (dest / "realesrgan-ncnn-vulkan.exe").resolve()
    assert exe.is_file()
    assert (dest / "models" / "realesr-animevideov3-x2.bin").is_file()
    assert not (dest / ".realesrgan_download.zip").exists()
    assert progress_calls == [(len(payload), len(payload))]


def test_hash_mismatch_is_rejected_and_cleans_archive(tmp_path: Path) -> None:
    payload = _make_zip_bytes({"realesrgan-ncnn-vulkan.exe": b"tampered"})
    release = EngineRelease(
        name="realesrgan-ncnn-vulkan",
        version="v0.2.5.0",
        platform="win32",
        url="https://example.invalid/realesrgan.zip",
        size_bytes=len(payload),
        sha256="0" * 64,
        executable_name="realesrgan-ncnn-vulkan.exe",
    )
    dest = tmp_path / "realesrgan"
    with pytest.raises(InstallError, match="SHA-256 mismatch"):
        install_realesrgan(release, dest, downloader=_FakeDownloader(payload))
    assert not (dest / ".realesrgan_download.zip").exists()
    assert not (dest / "realesrgan-ncnn-vulkan.exe").exists()


@pytest.mark.parametrize(
    "evil_name",
    [
        "../evil.exe",
        "models/../../escape.txt",
        "/etc/passwd",
        "C:/Windows/evil.exe",
        "..\\evil.bat",
    ],
)
def test_zip_slip_paths_are_rejected(tmp_path: Path, evil_name: str) -> None:
    archive = tmp_path / "evil.zip"
    archive.write_bytes(_make_zip_bytes({evil_name: b"boom"}))
    with pytest.raises(InstallError, match="rejected"):
        safe_extract_zip(archive, tmp_path / "dest")


def test_download_failure_includes_manual_steps(tmp_path: Path) -> None:
    release = realesrgan_release_for("win32")
    with pytest.raises(InstallError, match="Manual installation"):
        install_realesrgan(
            release,
            tmp_path / "rs",
            downloader=_FakeDownloader(error=DownloadError("connection refused")),
        )


def test_urllib_downloader_rejects_non_https_url(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="non-HTTPS"):
        UrllibFileDownloader().download("http://example.invalid/file.zip", tmp_path / "f.zip")


def test_cli_install_engine_respects_cancellation_and_yes_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _make_zip_bytes({"realesrgan-ncnn-vulkan.exe": b"fake"})
    fake_release = EngineRelease(
        name="realesrgan-ncnn-vulkan",
        version="v0.2.5.0",
        platform="win32",
        url="https://example.invalid/rs.zip",
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        executable_name="realesrgan-ncnn-vulkan.exe",
    )
    monkeypatch.setattr(cli, "realesrgan_release_for", lambda _p: fake_release)
    monkeypatch.setattr(cli, "UrllibFileDownloader", lambda: _FakeDownloader(payload))

    # Cancelled interactively
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert cli.main(["install-engine", "--dest", str(tmp_path / "cancel")]) == 0
    assert "Cancelled" in capsys.readouterr().out
    assert not (tmp_path / "cancel").exists()

    # Accepted via --yes
    dest = tmp_path / "ok"
    assert cli.main(["install-engine", "--yes", "--dest", str(dest)]) == 0
    assert (dest / "realesrgan-ncnn-vulkan.exe").is_file()
