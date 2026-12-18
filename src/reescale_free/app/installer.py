"""Guided, integrity-verified installation of the Real-ESRGAN AI engine (Q3)."""

from __future__ import annotations

import hashlib
import os
import zipfile
from collections.abc import Callable
from pathlib import Path

from ..domain.models import EngineRelease
from ..ports import FileDownloader

HASH_CHUNK_BYTES = 256 * 1024


class InstallError(RuntimeError):
    """Raised when an engine download, checksum check or extraction fails."""


def manual_install_steps(release: EngineRelease, destination: Path) -> str:
    """Clear manual fallback steps printed whenever automated installation fails."""
    return (
        f"Manual installation:\n"
        f"  1. Download {release.url}\n"
        f"  2. Verify SHA-256 equals {release.sha256}\n"
        f"  3. Unzip all files (including models/) into:\n"
        f"     {destination}"
    )


def verify_sha256(path: Path, expected_sha256: str) -> str:
    """Compute SHA-256 of ``path`` and raise :class:`InstallError` on mismatch."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    actual = digest.hexdigest().lower()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise InstallError(f"SHA-256 mismatch: expected {expected}, got {actual}")
    return actual


def safe_extract_zip(archive: Path, destination: Path) -> list[Path]:
    """Extract ``archive`` into ``destination``, rejecting any zip-slip traversal path."""
    dest_root = destination.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    try:
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                raw_name = member.filename.replace("\\", "/")
                if raw_name.startswith("/") or ":" in raw_name.split("/")[0]:
                    raise InstallError(f"unsafe archive path rejected: {member.filename!r}")
                parts = [p for p in raw_name.split("/") if p not in {"", "."}]
                if any(part == ".." for part in parts):
                    raise InstallError(f"zip-slip path rejected: {member.filename!r}")
                if not parts:
                    continue
                target = (dest_root / Path(*parts)).resolve()
                try:
                    target.relative_to(dest_root)
                except ValueError as exc:
                    raise InstallError(
                        f"zip-slip path escapes target directory: {member.filename!r}"
                    ) from exc
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    while chunk := src.read(HASH_CHUNK_BYTES):
                        dst.write(chunk)
                # Preserve executable permission bit on POSIX if present in zip attributes
                unix_mode = member.external_attr >> 16
                if unix_mode & 0o111:
                    try:
                        os.chmod(target, 0o755)
                    except OSError:
                        pass
                extracted.append(target)
    except zipfile.BadZipFile as exc:
        raise InstallError(f"downloaded archive is not a valid zip file: {exc}") from exc
    return extracted


def install_realesrgan(
    release: EngineRelease,
    destination: Path,
    *,
    downloader: FileDownloader,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Download, verify SHA-256, safely unzip, and return the installed executable path."""
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / ".realesrgan_download.zip"
    try:
        try:
            downloader.download(release.url, archive, progress=progress)
        except Exception as exc:
            raise InstallError(
                f"could not download {release.name}: {exc}\n\n"
                + manual_install_steps(release, destination)
            ) from exc

        try:
            verify_sha256(archive, release.sha256)
            extracted = safe_extract_zip(archive, destination)
        except InstallError as exc:
            raise InstallError(f"{exc}\n\n" + manual_install_steps(release, destination)) from exc
    finally:
        archive.unlink(missing_ok=True)

    # Locate the executable in the extracted files (either top-level or one subfolder down)
    exe_lower = release.executable_name.lower()
    for path in extracted:
        if path.name.lower() == exe_lower and path.is_file():
            try:
                os.chmod(path, 0o755)
            except OSError:
                pass
            return path
    raise InstallError(
        f"archive did not contain expected executable {release.executable_name!r}\n\n"
        + manual_install_steps(release, destination)
    )
