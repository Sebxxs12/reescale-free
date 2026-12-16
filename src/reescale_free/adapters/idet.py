"""Sample a video with FFmpeg's idet filter to infer its scan type."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..domain.models import ScanType
from ..ports import CommandRunner

IDET_TIMEOUT_S = 60.0
SAMPLE_SECONDS = 10
MAX_SAMPLE_FRAMES = 300
TELECINE_REPEATED_RATIO = 0.08
INTERLACED_RATIO = 0.08

_MULTI_FRAME_RE = re.compile(
    r"Multi frame detection:\s*TFF:\s*(\d+)\s+BFF:\s*(\d+)\s+"
    r"Progressive:\s*(\d+)\s+Undetermined:\s*(\d+)"
)
_REPEATED_FIELDS_RE = re.compile(
    r"Repeated Fields:\s*Neither:\s*(\d+)\s+Top:\s*(\d+)\s+Bottom:\s*(\d+)"
)
_INTERLACED_FIELD_ORDERS = frozenset({"tt", "bb", "tb", "bt"})


class ScanDetectionError(RuntimeError):
    """Raised when FFmpeg cannot analyze the sampled video segment."""


class FFmpegIdetAdapter:
    """ScanTypeDetector implementation backed by FFmpeg's idet filter."""

    def __init__(self, runner: CommandRunner, executable: str) -> None:
        self._runner = runner
        self._executable = executable

    def detect(self, path: Path, *, field_order: str) -> ScanType:
        return detect_scan_type(
            path,
            self._executable,
            self._runner,
            field_order=field_order,
        )


@dataclass(frozen=True)
class _IdetCounts:
    tff: int
    bff: int
    progressive: int
    undetermined: int
    repeated: int
    repeated_total: int


def detect_scan_type(
    path: Path,
    executable: str,
    runner: CommandRunner,
    *,
    field_order: str,
) -> ScanType:
    """Run idet on a bounded sample and classify the source scan type."""
    command = (
        executable,
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-ss",
        "0",
        "-i",
        str(path),
        "-t",
        str(SAMPLE_SECONDS),
        "-vf",
        "idet",
        "-frames:v",
        str(MAX_SAMPLE_FRAMES),
        "-an",
        "-f",
        "null",
        "-",
    )
    result = runner.run(command, timeout=IDET_TIMEOUT_S)
    if not result.ok:
        detail = _first_line(result.stderr) or f"exit code {result.returncode}"
        raise ScanDetectionError(f"FFmpeg could not analyze {path}: {detail}")
    return parse_idet_scan_type(result.stderr, field_order=field_order)


def parse_idet_scan_type(output: str, *, field_order: str = "unknown") -> ScanType:
    """Classify FFmpeg idet summary counts, using stream field order as evidence."""
    counts = _parse_idet_counts(output)
    total = counts.tff + counts.bff + counts.progressive + counts.undetermined
    interlaced = counts.tff + counts.bff
    if (
        total
        and counts.repeated_total
        and counts.repeated / counts.repeated_total >= TELECINE_REPEATED_RATIO
        and interlaced / total >= INTERLACED_RATIO
    ):
        return ScanType.TELECINED

    normalized_order = field_order.casefold()
    if normalized_order == "progressive":
        return ScanType.PROGRESSIVE
    if normalized_order in _INTERLACED_FIELD_ORDERS:
        return ScanType.INTERLACED

    if total and interlaced / total >= INTERLACED_RATIO:
        return ScanType.INTERLACED
    if total and counts.progressive / total >= 0.5:
        return ScanType.PROGRESSIVE
    return ScanType.UNKNOWN


def _parse_idet_counts(output: str) -> _IdetCounts:
    multi_frame_matches = list(_MULTI_FRAME_RE.finditer(output))
    if not multi_frame_matches:
        raise ScanDetectionError("FFmpeg idet output did not contain frame-detection counts")
    tff, bff, progressive, undetermined = (int(value) for value in multi_frame_matches[-1].groups())

    repeated_matches = list(_REPEATED_FIELDS_RE.finditer(output))
    if repeated_matches:
        neither, top, bottom = (int(value) for value in repeated_matches[-1].groups())
        repeated = top + bottom
        repeated_total = neither + repeated
    else:
        repeated = 0
        repeated_total = 0

    return _IdetCounts(tff, bff, progressive, undetermined, repeated, repeated_total)


def _first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""
