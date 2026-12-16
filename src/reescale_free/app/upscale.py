"""Run the Phase 3 FFmpeg-only Lanczos baseline."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from ..domain.filters import choose_filter_chain, processed_frame_rate
from ..domain.models import JobSettings
from ..ports import (
    CommandRunner,
    EncodeCommandBuilder,
    MediaInfoReader,
    ScanTypeDetector,
    UpscaleEngine,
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


def upscale_realesrgan(
    input_path: Path,
    output_path: Path,
    settings: JobSettings,
    *,
    reader: MediaInfoReader,
    scan_detector: ScanTypeDetector,
    command_builder: EncodeCommandBuilder,
    engine: UpscaleEngine,
    runner: CommandRunner,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[tuple[str, ...], ...]:
    """Extract, upscale, fit and encode a video using Real-ESRGAN."""
    if settings.engine != "realesrgan":
        raise UpscaleError("the Real-ESRGAN pipeline requires the realesrgan engine")
    _validate_output(input_path, output_path, force=force)
    media_info = probe_media(input_path, reader, scan_detector)

    try:
        filters = choose_filter_chain(
            media_info.scan_type,
            deinterlace=settings.deinterlace,
            denoise=settings.denoise,
        )
        frame_rate = processed_frame_rate(media_info.fps, filters)
    except ValueError as exc:
        raise UpscaleError(str(exc)) from exc

    with TemporaryDirectory(prefix="reescale_free_") as temporary_path:
        workspace = Path(temporary_path)
        input_frames = workspace / "input"
        upscaled_frames = workspace / "upscaled"
        frame_pattern = input_frames / f"frame_%08d.{settings.frame_format}"
        output_pattern = upscaled_frames / f"frame_%08d.{settings.frame_format}"

        extraction_command = command_builder.build_extract_frames(
            input_path,
            frame_pattern,
            media_info,
            settings,
        )
        upscale_command = engine.build_command(input_frames, upscaled_frames, settings)
        encode_command = command_builder.build_from_frames(
            output_pattern,
            input_path,
            output_path,
            media_info,
            settings,
            frame_rate,
            force=force,
        )
        commands = (extraction_command, upscale_command, encode_command)
        if dry_run:
            return commands

        try:
            input_frames.mkdir()
            upscaled_frames.mkdir()
        except OSError as exc:
            raise UpscaleError(f"could not create temporary frame directories: {exc}") from exc

        _run_checked(runner, extraction_command, "FFmpeg frame extraction failed")
        input_files = _frame_files(input_frames, settings.frame_format)
        if not input_files:
            raise UpscaleError("FFmpeg frame extraction produced no frames")

        engine.upscale_frames(input_frames, upscaled_frames, settings)
        output_files = _frame_files(upscaled_frames, settings.frame_format)
        if len(output_files) != len(input_files):
            raise UpscaleError(
                f"Real-ESRGAN produced {len(output_files)} frames; expected {len(input_files)}"
            )
        if tuple(path.name for path in output_files) != tuple(path.name for path in input_files):
            raise UpscaleError("Real-ESRGAN output frame names do not match the input frames")

        _run_checked(runner, encode_command, "FFmpeg encode failed")
        return commands


def _frame_files(directory: Path, frame_format: str) -> tuple[Path, ...]:
    return tuple(sorted(directory.glob(f"frame_*.{frame_format}")))


def _run_checked(runner: CommandRunner, command: tuple[str, ...], failure: str) -> None:
    result = runner.run(command)
    if not result.ok:
        detail = _first_line(result.stderr) or f"exit code {result.returncode}"
        raise UpscaleError(f"{failure}: {detail}")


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
