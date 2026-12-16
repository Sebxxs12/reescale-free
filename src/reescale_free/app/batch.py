"""Batch queue orchestration for a folder of media files."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path


class BatchError(RuntimeError):
    """Raised for a batch-level failure that cannot be recovered."""


MEDIA_EXTENSIONS = frozenset({".mkv", ".mp4", ".mov", ".avi", ".webm", ".mxf", ".mpeg", ".mpg"})


def discover_media(
    directory: Path,
    *,
    patterns: Sequence[str] | None = None,
) -> tuple[Path, ...]:
    if not directory.is_dir():
        raise BatchError(f"input directory not found: {directory}")
    if patterns:
        found: set[Path] = set()
        for pattern in patterns:
            found.update(directory.glob(pattern))
    else:
        found = {
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS
        }
    return tuple(sorted(path for path in found if path.is_file()))


def batch_upscale(
    input_directory: Path,
    output_directory: Path,
    *,
    patterns: Sequence[str] | None = None,
    force: bool = False,
    processor: Callable[[Path, Path], None],
) -> tuple[list[Path], list[tuple[Path, str]], list[Path]]:
    """Process files sequentially, keeping per-file failures isolated."""
    sources = discover_media(input_directory, patterns=patterns)
    output_directory.mkdir(parents=True, exist_ok=True)
    succeeded: list[Path] = []
    failed: list[tuple[Path, str]] = []
    skipped: list[Path] = []

    log_path = output_directory / "batch.log"
    for source in sources:
        output = output_directory / f"{source.stem}{source.suffix}"
        if output.exists() and not force:
            skipped.append(source)
            _append_log(log_path, source, "SKIPPED", "output already exists")
            continue
        try:
            processor(source, output)
        except Exception as exc:  # noqa: BLE001 - isolate every processor failure
            failed.append((source, str(exc)))
            _append_log(log_path, source, "FAILED", str(exc))
        else:
            succeeded.append(source)
            _append_log(log_path, source, "SUCCEEDED", str(output))

    return succeeded, failed, skipped


def format_batch_summary(
    succeeded: Iterable[Path],
    failed: Iterable[tuple[Path, str]],
    skipped: Iterable[Path],
) -> str:
    succeeded_count = sum(1 for _ in succeeded)
    failed_items = tuple(failed)
    skipped_count = sum(1 for _ in skipped)
    lines = [
        f"Succeeded: {succeeded_count}",
        f"Failed: {len(failed_items)}",
        f"Skipped: {skipped_count}",
    ]
    for path, error in failed_items:
        lines.append(f"FAILED {path}: {error}")
    return "\n".join(lines)


def _append_log(log_path: Path, source: Path, status: str, detail: str) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{status} {source} :: {detail}\n")
