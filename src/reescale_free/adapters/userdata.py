"""Per-user data folders where downloaded AI engines live."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = "reescale-free"

# Tool name -> folder inside the user data dir.
ENGINE_FOLDERS = {
    "realesrgan-ncnn-vulkan": "realesrgan",
    "rife-ncnn-vulkan": "rife",
}


def user_data_dir(platform: str | None = None) -> Path:
    """``%LOCALAPPDATA%/reescale-free`` on Windows, the XDG/macOS equivalent elsewhere."""
    platform = platform or sys.platform
    home = Path.home()
    if platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else home / "AppData" / "Local") / APP_DIR
    if platform == "darwin":
        return home / "Library" / "Application Support" / APP_DIR
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else home / ".local" / "share") / APP_DIR


def engine_dir(tool: str, platform: str | None = None) -> Path | None:
    """Folder searched for ``tool`` inside the user data dir (``None`` if not an engine)."""
    folder = ENGINE_FOLDERS.get(tool)
    return user_data_dir(platform) / folder if folder else None


def engine_candidates(tool: str, platform: str | None = None) -> list[Path]:
    """Places to look for an engine executable that is not on ``PATH``, in order:

    1. the user data dir (``.../reescale-free/realesrgan/``) and its direct subfolders,
       because release zips usually unpack into a versioned folder;
    2. next to the running executable (the packaged desktop app), also in a
       ``realesrgan/`` subfolder.
    """
    platform = platform or sys.platform
    folder = ENGINE_FOLDERS.get(tool)
    if folder is None:
        return []
    exe = f"{tool}.exe" if platform.startswith("win") else tool
    roots: list[Path] = []
    data = engine_dir(tool, platform)
    if data is not None:
        roots.append(data)
        if data.is_dir():
            roots += sorted(child for child in data.iterdir() if child.is_dir())
    app_dir = Path(sys.executable).resolve().parent
    roots += [app_dir, app_dir / folder]
    return [root / exe for root in roots]
