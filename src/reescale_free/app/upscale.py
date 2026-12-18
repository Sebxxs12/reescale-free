"""Run the Phase 3 FFmpeg-only Lanczos baseline."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from ..domain.aspect import auto_model_scale, target_dimensions
from ..domain.filters import choose_filter_chain, processed_frame_rate, resolve_denoise_level
from ..domain.models import SCALE_AUTO, JobSettings, MediaInfo
from ..ports import (
    CommandRunner,
    DiskSpaceChecker,
    EncodeCommandBuilder,
    FrameInterpolator,
    MediaInfoReader,
    ScanTypeDetector,
    StateStore,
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
    preview_start: float = 0,
    preview_seconds: float | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[str, ...]:
    """Probe, build and optionally run a single-file Lanczos encode."""
    if settings.engine != "lanczos":
        raise UpscaleError("Phase 3 supports only the lanczos engine")
    _validate_output(input_path, output_path, force=force)
    media_info = probe_media(input_path, reader, scan_detector)
    settings = _resolve_prefilter(settings, media_info, log=log)
    settings = _resolve_prefilter(settings, media_info, log=log)
    command = command_builder.build(
        input_path,
        output_path,
        media_info,
        settings,
        force=force,
        preview_start=preview_start,
        preview_seconds=preview_seconds,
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
    resume: bool = False,
    state_store: StateStore | None = None,
    disk_checker: DiskSpaceChecker | None = None,
    progress: Callable[[int, int], None] | None = None,
    interpolator: FrameInterpolator | None = None,
    log: Callable[[str], None] | None = None,
    preview_start: float = 0,
    preview_seconds: float | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Extract, upscale, fit and encode a video using Real-ESRGAN."""
    if settings.engine != "realesrgan":
        raise UpscaleError("the Real-ESRGAN pipeline requires the realesrgan engine")
    if preview_start < 0:
        raise UpscaleError("preview start must be zero or greater")
    if preview_seconds is not None and preview_seconds <= 0:
        raise UpscaleError("preview duration must be greater than zero")
    _validate_output(input_path, output_path, force=force)
    media_info = probe_media(input_path, reader, scan_detector)
    settings = _resolve_prefilter(settings, media_info, log=log)

    if settings.scale == SCALE_AUTO:
        # Only the animevideov3 model has x2/x3/x4 variants; the x4plus family is x4 only.
        supported = (2, 3, 4) if settings.model == "realesr-animevideov3" else (4,)
        try:
            chosen = auto_model_scale(media_info.height, settings.target_height, supported)
        except ValueError as exc:
            raise UpscaleError(str(exc)) from exc
        settings = replace(settings, scale=chosen)
        if log is not None:
            log(
                f"Scale: auto -> {chosen}x "
                f"({media_info.width}x{media_info.height} source, {settings.target_height}p target)"
            )

    try:
        filters = choose_filter_chain(
            media_info.scan_type,
            deinterlace=settings.deinterlace,
            denoise=settings.denoise,
        )
        frame_rate = processed_frame_rate(media_info.fps, filters)
        interpolation_scale = (
            settings.interpolation_scale if settings.interpolation == "rife" else 1
        )
        if settings.interpolation not in {"off", "rife"}:
            raise UpscaleError("interpolation must be off or rife")
        if settings.interpolation == "rife" and interpolation_scale not in {2, 3, 4}:
            raise UpscaleError("interpolation scale must be 2, 3, or 4")
        processed_rate = processed_frame_rate(media_info.fps, filters)
        frame_rate = processed_rate * interpolation_scale
        if preview_start > 0 or preview_seconds is not None:
            remaining = max(0.0, media_info.duration_s - preview_start)
            effective_duration = (
                min(remaining, preview_seconds) if preview_seconds is not None else remaining
            )
            base_total_frames = (
                max(1, math.floor(effective_duration * float(processed_rate)))
                if effective_duration > 0
                else 0
            )
        else:
            base_total_frames = math.ceil(media_info.duration_s * float(processed_rate))
        total_frames = base_total_frames * interpolation_scale
        width, height = target_dimensions(
            media_info.width,
            media_info.height,
            media_info.sar,
            settings.target_height,
        )
    except ValueError as exc:
        raise UpscaleError(str(exc)) from exc

    if settings.chunk_size < 1:
        raise UpscaleError("chunk size must be one or greater")
    if total_frames < 1:
        raise UpscaleError("the input produced no frames")

    settings_hash = _settings_hash(input_path, output_path, settings)
    if dry_run:
        workspace = output_path.parent / f".{output_path.name}.reescale_free"
        chunk_input = workspace / "chunk_00000" / "input"
        chunk_output = workspace / "chunk_00000" / "output"
        frame_pattern = chunk_input / f"frame_%08d.{settings.frame_format}"
        extraction_command = command_builder.build_extract_frames(
            input_path,
            frame_pattern,
            media_info,
            settings,
            start_frame=0,
            frame_count=min(settings.chunk_size, total_frames),
            preview_start=preview_start,
        )
        completed_pattern = workspace / "frames" / f"frame_%08d.{settings.frame_format}"
        encode_command = command_builder.build_from_frames(
            completed_pattern,
            input_path,
            output_path,
            media_info,
            settings,
            frame_rate,
            force=force,
            preview_start=preview_start,
            preview_seconds=preview_seconds,
        )
        upscale_command = engine.build_command(chunk_input, chunk_output, settings)
        if settings.interpolation == "rife":
            if interpolator is None:
                raise UpscaleError("RIFE interpolation is enabled but no interpolator is available")
            interpolated_output = workspace / "chunk_00000" / "interpolated"
            rife_command = interpolator.build_command(
                chunk_output,
                interpolated_output,
                settings,
            )
            return (extraction_command, upscale_command, rife_command, encode_command)
        return (extraction_command, upscale_command, encode_command)

    state = _resume_state(
        state_store,
        resume=resume,
        settings_hash=settings_hash,
        input_path=input_path,
        output_path=output_path,
        chunk_size=settings.chunk_size,
        total_frames=total_frames,
    )

    workspace = output_path.parent / f".{output_path.name}.reescale_free"
    completed_frames = workspace / "frames"
    completed_frames.mkdir(parents=True, exist_ok=True)
    if not resume:
        _clear_directory(completed_frames)

    required_bytes = _estimated_storage_bytes(total_frames, width, height)
    if disk_checker is not None:
        try:
            free_bytes = disk_checker.free_bytes(workspace)
        except OSError as exc:
            raise UpscaleError(f"could not check free disk space: {exc}") from exc
        if free_bytes < required_bytes:
            raise UpscaleError(
                f"not enough disk space: need about "
                f"{required_bytes / 1024 / 1024:.1f} MiB, "
                f"only {free_bytes / 1024 / 1024:.1f} MiB free"
            )

    chunk_count = math.ceil(base_total_frames / settings.chunk_size)
    raw_completed = state.get("completed_chunks", [])
    completed_chunk_values = raw_completed if isinstance(raw_completed, list) else []
    completed_chunks = {chunk for chunk in completed_chunk_values if isinstance(chunk, int)}

    for chunk_index in range(chunk_count):
        start_frame = chunk_index * settings.chunk_size
        frame_count = min(settings.chunk_size, base_total_frames - start_frame)
        existing_count = len(
            _frame_range(
                completed_frames,
                settings.frame_format,
                start_frame * interpolation_scale,
                frame_count * interpolation_scale,
            )
        )
        if chunk_index in completed_chunks and existing_count == frame_count * interpolation_scale:
            if progress is not None:
                progress(
                    min((start_frame + frame_count) * interpolation_scale, total_frames),
                    total_frames,
                )
            continue

        chunk_input = workspace / f"chunk_{chunk_index:05d}" / "input"
        chunk_output = workspace / f"chunk_{chunk_index:05d}" / "output"
        interpolated_output = workspace / f"chunk_{chunk_index:05d}" / "interpolated"
        chunk_input.mkdir(parents=True, exist_ok=True)
        chunk_output.mkdir(parents=True, exist_ok=True)
        interpolated_output.mkdir(parents=True, exist_ok=True)
        _clear_directory(chunk_input)
        _clear_directory(chunk_output)
        _clear_directory(interpolated_output)

        frame_pattern = chunk_input / f"frame_%08d.{settings.frame_format}"
        extraction_command = command_builder.build_extract_frames(
            input_path,
            frame_pattern,
            media_info,
            settings,
            start_frame=start_frame,
            frame_count=frame_count,
            preview_start=preview_start,
        )
        _run_checked(runner, extraction_command, "FFmpeg frame extraction failed")
        input_files = _frame_files(chunk_input, settings.frame_format)
        is_final_chunk = chunk_index == chunk_count - 1
        if is_final_chunk and len(input_files) == 0 and start_frame > 0:
            total_frames = start_frame * interpolation_scale
            break
        if is_final_chunk and 0 < len(input_files) < frame_count:
            frame_count = len(input_files)
            total_frames = (start_frame + frame_count) * interpolation_scale
        elif len(input_files) != frame_count:
            raise UpscaleError(
                f"FFmpeg extracted {len(input_files)} frames; expected {frame_count}"
            )

        engine.upscale_frames(chunk_input, chunk_output, settings)
        source_output_files = _frame_files(chunk_output, settings.frame_format)
        if len(source_output_files) != len(input_files):
            raise UpscaleError(
                f"Real-ESRGAN produced {len(source_output_files)} frames; "
                f"expected {len(input_files)}"
            )
        if tuple(path.name for path in source_output_files) != tuple(
            path.name for path in input_files
        ):
            raise UpscaleError("Real-ESRGAN output frame names do not match the input frames")

        if settings.interpolation == "rife":
            if interpolator is None:
                raise UpscaleError("RIFE interpolation is enabled but no interpolator is available")
            interpolator.interpolate_frames(
                chunk_output,
                interpolated_output,
                settings,
            )
            output_files = _frame_files(interpolated_output, settings.frame_format)
            expected_output_count = len(input_files) * settings.interpolation_scale
            if len(output_files) != expected_output_count:
                raise UpscaleError(
                    f"RIFE produced {len(output_files)} frames; expected {expected_output_count}"
                )
        else:
            output_files = source_output_files

        for local_index, output_file in enumerate(output_files):
            global_index = start_frame * interpolation_scale + local_index
            destination = completed_frames / f"frame_{global_index:08d}.{settings.frame_format}"
            try:
                output_file.replace(destination)
            except OSError as exc:
                raise UpscaleError(f"could not store upscaled frame {global_index}: {exc}") from exc

        completed_chunks.add(chunk_index)
        state = _state(
            settings_hash=settings_hash,
            input_path=input_path,
            output_path=output_path,
            chunk_size=settings.chunk_size,
            total_frames=total_frames,
            completed_chunks=completed_chunks,
        )
        if state_store is not None:
            state_store.save(state)
        if progress is not None:
            progress(
                min((start_frame + frame_count) * interpolation_scale, total_frames),
                total_frames,
            )

    completed_files = _frame_files(completed_frames, settings.frame_format)
    if len(completed_files) != total_frames:
        raise UpscaleError(
            f"upscaled frame count mismatch: got {len(completed_files)}, expected {total_frames}"
        )

    completed_pattern = completed_frames / f"frame_%08d.{settings.frame_format}"
    encode_command = command_builder.build_from_frames(
        completed_pattern,
        input_path,
        output_path,
        media_info,
        settings,
        frame_rate,
        force=force,
        preview_start=preview_start,
        preview_seconds=preview_seconds,
    )
    _run_checked(runner, encode_command, "FFmpeg encode failed")
    _clear_directory(workspace)
    try:
        workspace.rmdir()
    except OSError:
        pass
    if state_store is not None:
        state_store.clear()
    return (encode_command,)


def _settings_hash(input_path: Path, output_path: Path, settings: JobSettings) -> str:
    payload = {
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "settings": asdict(settings),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _resume_state(
    state_store: StateStore | None,
    *,
    resume: bool,
    settings_hash: str,
    input_path: Path,
    output_path: Path,
    chunk_size: int,
    total_frames: int,
) -> dict[str, object]:
    if state_store is None:
        return _state(
            settings_hash=settings_hash,
            input_path=input_path,
            output_path=output_path,
            chunk_size=chunk_size,
            total_frames=total_frames,
            completed_chunks=set(),
        )

    existing = state_store.load() if resume else None
    if not resume:
        state_store.clear()
        return _state(
            settings_hash=settings_hash,
            input_path=input_path,
            output_path=output_path,
            chunk_size=chunk_size,
            total_frames=total_frames,
            completed_chunks=set(),
        )
    if existing is None:
        return _state(
            settings_hash=settings_hash,
            input_path=input_path,
            output_path=output_path,
            chunk_size=chunk_size,
            total_frames=total_frames,
            completed_chunks=set(),
        )

    if existing.get("settings_hash") != settings_hash:
        raise UpscaleError("resume refused: job settings or input/output paths changed")
    if existing.get("chunk_size") != chunk_size:
        raise UpscaleError("resume refused: chunk size changed")
    if existing.get("total_frames") != total_frames:
        raise UpscaleError("resume refused: frame count changed")
    return existing


def _state(
    *,
    settings_hash: str,
    input_path: Path,
    output_path: Path,
    chunk_size: int,
    total_frames: int,
    completed_chunks: set[int],
) -> dict[str, object]:
    return {
        "version": 1,
        "settings_hash": settings_hash,
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "chunk_size": chunk_size,
        "total_frames": total_frames,
        "completed_chunks": sorted(completed_chunks),
    }


def _estimated_storage_bytes(total_frames: int, width: int, height: int) -> int:
    raw_rgba_bytes = total_frames * width * height * 4
    return int(raw_rgba_bytes * 1.5)


def _frame_range(
    directory: Path,
    frame_format: str,
    start_frame: int,
    frame_count: int,
) -> tuple[Path, ...]:
    return tuple(
        path
        for index in range(start_frame, start_frame + frame_count)
        if (path := directory / f"frame_{index:08d}.{frame_format}").exists()
    )


def _clear_directory(directory: Path) -> None:
    if not directory.exists():
        return
    for child in sorted(directory.iterdir(), key=lambda path: str(path)):
        if child.is_dir() and not child.is_symlink():
            _clear_directory(child)
            child.rmdir()
        else:
            child.unlink(missing_ok=True)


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


def _resolve_prefilter(
    settings: JobSettings,
    media_info: MediaInfo,
    *,
    log: Callable[[str], None] | None = None,
) -> JobSettings:
    try:
        level, auto_deband, note = resolve_denoise_level(
            settings.denoise,
            height=media_info.height,
            bitrate_kbps=media_info.bitrate_kbps,
        )
    except ValueError as exc:
        raise UpscaleError(str(exc)) from exc
    if note is not None and log is not None:
        log(note)
    if level != settings.denoise or (auto_deband and not settings.deband):
        return replace(settings, denoise=level, deband=settings.deband or auto_deband)
    return settings


def _first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""
