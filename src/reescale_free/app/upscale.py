"""Run the Phase 3 FFmpeg-only Lanczos baseline."""

from __future__ import annotations

from pathlib import Path

from ..domain.models import JobSettings
from ..ports import (
    CommandRunner,
    EncodeCommandBuilder,
    MediaInfoReader,
    ScanTypeDetector,
)
from .probe import probe_media


class UpscaleError(RuntimeError):
    """Raised when an upscale cannot be safely started or completed."""


def upscale_lanczos(
    input_path: Path,
    output_path: Path,
    settings: JobSettings,
    *,
    reader: MediaInfoReader,
    scan_detector: ScanTypeDetector,
    command_builder: EncodeCommandBuilder,
    runner: CommandRunner,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[str, ...]:
    """Probe, build and optionally run a single-file Lanczos encode."""
    if settings.engine != "lanczos":
        raise UpscaleError("Phase 3 supports only the lanczos engine")
    _validate_output(input_path, output_path, force=force)
    media_info = probe_media(input_path, reader, scan_detector)
    command = command_builder.build(
        input_path,
        output_path,
        media_info,
        settings,
        force=force,
    )
    if dry_run:
        return command

    result = runner.run(command)
    if not result.ok:
        detail = _first_line(result.stderr) or f"exit code {result.returncode}"
        raise UpscaleError(f"FFmpeg encode failed: {detail}")
    return command


def _validate_output(input_path: Path, output_path: Path, *, force: bool) -> None:
    try:
        source_resolved = input_path.resolve()
        output_resolved = output_path.resolve()
    except (OSError, RuntimeError) as exc:
        raise UpscaleError(f"could not safely resolve input/output paths: {exc}") from exc

    if source_resolved == output_resolved:
        raise UpscaleError("output must be different from input")

    if output_path.exists():
        if input_path.exists():
            try:
                if input_path.samefile(output_path):
                    raise UpscaleError("output refers to the input file; refusing to overwrite it")
            except OSError as exc:
                raise UpscaleError(f"could not verify output file identity: {exc}") from exc
        if not force:
            raise UpscaleError(f"output already exists: {output_path} (use --force to replace it)")


def _first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""
