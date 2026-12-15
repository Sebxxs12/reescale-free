"""Filesystem disk-space adapter."""

from __future__ import annotations

import shutil
from pathlib import Path


class DiskSpaceChecker:
    """Return available bytes using the host filesystem."""

    def free_bytes(self, directory: Path) -> int:
        directory.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(directory).free
