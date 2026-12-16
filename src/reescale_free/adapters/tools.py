"""Locating executables on the machine."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _is_windows() -> bool:
    """Single place that asks the OS question, so tests can patch it without touching
    ``sys.platform`` (which Python's own ``shutil`` also reads)."""
    return sys.platform.startswith("win")


class PathToolLocator:
    """Finds a tool by bare name (searching ``PATH``) or by explicit file path."""

    def which(self, name: str) -> str | None:
        if os.sep in name or (os.altsep is not None and os.altsep in name):
            return self._explicit(Path(name))
        found = shutil.which(name)
        if found is not None:
            return found
        return self._winget_ffmpeg_tool(name)

    @staticmethod
    def _winget_ffmpeg_tool(name: str) -> str | None:
        if not _is_windows() or name not in {"ffmpeg", "ffprobe"}:
            return None
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data is None:
            return None

        packages = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        for binary_dir in sorted(packages.glob("Gyan.FFmpeg_*/ffmpeg-*-full_build/bin")):
            binary = binary_dir / f"{name}.exe"
            if binary.is_file():
                return str(binary)
        return None

    @staticmethod
    def _explicit(path: Path) -> str | None:
        candidates = [path]
        if _is_windows() and path.suffix == "":
            candidates.append(path.with_suffix(".exe"))
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        return None
