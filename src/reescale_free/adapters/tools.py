"""Locating executables on the machine."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


class PathToolLocator:
    """Finds a tool by bare name (searching ``PATH``) or by explicit file path."""

    def which(self, name: str) -> str | None:
        if os.sep in name or (os.altsep is not None and os.altsep in name):
            return self._explicit(Path(name))
        return shutil.which(name)

    @staticmethod
    def _explicit(path: Path) -> str | None:
        candidates = [path]
        if sys.platform.startswith("win") and path.suffix == "":
            candidates.append(path.with_suffix(".exe"))
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        return None
