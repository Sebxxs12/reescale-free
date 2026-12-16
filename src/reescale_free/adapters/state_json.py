"""JSON persistence for resumable upscale jobs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JSONStateStore:
    """Read, write, and clear a JSON state file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise StateStoreError(f"could not read state file {self.path}: {exc}") from exc
        if not isinstance(value, dict):
            raise StateStoreError(f"state file is not a JSON object: {self.path}")
        return value

    def save(self, state: dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(state, handle, indent=2, sort_keys=True)
            temporary.replace(self.path)
        except OSError as exc:
            raise StateStoreError(f"could not write state file {self.path}: {exc}") from exc

    def clear(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError as exc:
            raise StateStoreError(f"could not clear state file {self.path}: {exc}") from exc


class StateStoreError(RuntimeError):
    """Raised when resumable state cannot be loaded or persisted."""
