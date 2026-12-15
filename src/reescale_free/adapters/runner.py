"""Real command runner built on :mod:`subprocess`."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

from ..domain.models import CommandResult

# Conventional shell exit codes, reused so callers can tell failures apart.
EXIT_NOT_EXECUTABLE = 126
EXIT_NOT_FOUND = 127
EXIT_TIMEOUT = 124


class SubprocessRunner:
    """Runs commands as argument lists (never through a shell)."""

    def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        command = tuple(args)
        try:
            proc = subprocess.run(
                list(command),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            return CommandResult(command, EXIT_NOT_FOUND, "", str(exc))
        except subprocess.TimeoutExpired:
            return CommandResult(command, EXIT_TIMEOUT, "", f"timed out after {timeout}s")
        except OSError as exc:
            return CommandResult(command, EXIT_NOT_EXECUTABLE, "", str(exc))
        return CommandResult(command, proc.returncode, proc.stdout, proc.stderr)
