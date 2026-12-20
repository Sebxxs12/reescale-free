"""Run the Phase 3 FFmpeg-only Lanczos baseline."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from ..domain.aspect import auto_model_scale, target_dimensions
from ..domain.dedup import THUMB_BYTES, group_unique_indices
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
    stage: Callable[[str, int, int, str], None] | None = None,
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
    segments_dir = workspace / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    if not resume:
        _clear_directory(segments_dir)

    chunk_count = math.ceil(base_total_frames / settings.chunk_size)
    chunk_frames = min(total_frames, settings.chunk_size * interpolation_scale)
    required_bytes = _estimated_storage_bytes(chunk_frames, total_frames, width, height)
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

    raw_completed = state.get("completed_chunks", [])
    completed_chunk_values = raw_completed if isinstance(raw_completed, list) else []
    completed_chunks = {chunk for chunk in completed_chunk_values if isinstance(chunk, int)}
    segment_paths: list[Path] = []
    final_command: tuple[str, ...] | None = None

    for chunk_index in range(chunk_count):
        start_frame = chunk_index * settings.chunk_size
        frame_count = min(settings.chunk_size, base_total_frames - start_frame)
        segment_path = segments_dir / f"chunk_{chunk_index:05d}.mkv"
        if chunk_count > 1 and chunk_index in completed_chunks and segment_path.is_file():
            segment_paths.append(segment_path)
            if progress is not None:
                progress(
                    min((start_frame + frame_count) * interpolation_scale, total_frames),
                    total_frames,
                )
            continue

        chunk_dir = workspace / f"chunk_{chunk_index:05d}"
        chunk_input = chunk_dir / "input"
        chunk_output = chunk_dir / "output"
        interpolated_output = chunk_dir / "interpolated"
        chunk_input.mkdir(parents=True, exist_ok=True)
        chunk_output.mkdir(parents=True, exist_ok=True)
        interpolated_output.mkdir(parents=True, exist_ok=True)
        _clear_directory(chunk_input)
        _clear_directory(chunk_output)
        _clear_directory(interpolated_output)

        frame_pattern = chunk_input / f"frame_%08d.{settings.frame_format}"
        if stage is not None:
            stage(
                "extract",
                chunk_index + 1,
                chunk_count,
                f"Extracting chunk {chunk_index + 1}/{chunk_count}",
            )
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
            _clear_directory(chunk_dir)
            break
        if is_final_chunk and 0 < len(input_files) < frame_count:
            frame_count = len(input_files)
            total_frames = (start_frame + frame_count) * interpolation_scale
        elif len(input_files) != frame_count:
            raise UpscaleError(
                f"FFmpeg extracted {len(input_files)} frames; expected {frame_count}"
            )

        if settings.dedup:
            source_output_files = _upscale_deduplicated(
                chunk_dir,
                chunk_input,
                chunk_output,
                input_files,
                command_builder=command_builder,
                runner=runner,
                engine=engine,
                settings=settings,
                chunk_index=chunk_index,
                chunk_count=chunk_count,
                stage=stage,
                log=log,
            )
        else:
            if stage is not None:
                stage(
                    "upscale",
                    chunk_index + 1,
                    chunk_count,
                    f"AI upscaling chunk {chunk_index + 1}/{chunk_count} ({len(input_files)} frames)",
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
            encoded_frames_dir = interpolated_output
        else:
            output_files = source_output_files
            encoded_frames_dir = chunk_output

        # Ensure contiguous 0-based numbering for FFmpeg image2 demuxer
        for local_index, output_file in enumerate(output_files):
            expected_name = f"frame_{local_index:08d}.{settings.frame_format}"
            if output_file.name != expected_name:
                output_file.replace(encoded_frames_dir / expected_name)

        # Keep one tiny preview image for live GUI updates
        if output_files:
            preview_copy = workspace / f"latest_preview.{settings.frame_format}"
            try:
                preview_copy.write_bytes(
                    (
                        encoded_frames_dir
                        / f"frame_{len(output_files) - 1:08d}.{settings.frame_format}"
                    ).read_bytes()
                )
            except OSError:
                pass

        chunk_pattern = encoded_frames_dir / f"frame_%08d.{settings.frame_format}"
        if stage is not None:
            stage(
                "encode",
                chunk_index + 1,
                chunk_count,
                f"Encoding chunk {chunk_index + 1}/{chunk_count}",
            )
        if chunk_count == 1:
            final_command = command_builder.build_from_frames(
                chunk_pattern,
                input_path,
                output_path,
                media_info,
                settings,
                frame_rate,
                force=force,
                preview_start=preview_start,
                preview_seconds=preview_seconds,
            )
            _run_checked(runner, final_command, "FFmpeg encode failed")
        else:
            segment_command = command_builder.build_encode_chunk(
                chunk_pattern,
                segment_path,
                media_info,
                settings,
                frame_rate,
            )
            _run_checked(runner, segment_command, f"FFmpeg chunk {chunk_index} encode failed")
            segment_paths.append(segment_path)

        # Immediately reclaim temporary PNG storage for this chunk before moving on
        _clear_directory(chunk_dir)
        try:
            chunk_dir.rmdir()
        except OSError:
            pass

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

    if chunk_count > 1:
        if stage is not None:
            stage("concat", chunk_count, chunk_count, f"Merging {len(segment_paths)} chunks")
        if not segment_paths:
            raise UpscaleError("no encoded chunks were produced")
        concat_list = workspace / "concat.txt"
        lines = [
            f"file '{str(path.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for path in segment_paths
        ]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
        final_command = command_builder.build_concat_chunks(
            concat_list,
            input_path,
            output_path,
            force=force,
            preview_start=preview_start,
            preview_seconds=preview_seconds,
        )
        _run_checked(runner, final_command, "FFmpeg concat failed")

    assert final_command is not None
    _clear_directory(workspace)
    try:
        workspace.rmdir()
    except OSError:
        pass
    if state_store is not None:
        state_store.clear()
    return (final_command,)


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


def _estimated_storage_bytes(chunk_frames: int, total_frames: int, width: int, height: int) -> int:
    """Peak temporary storage for one active chunk of PNG frames plus encoded segments."""
    one_chunk_png_bytes = int(chunk_frames * width * height * 1.5)
    encoded_segments_bytes = total_frames * 32_000
    return one_chunk_png_bytes + encoded_segments_bytes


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


def _upscale_deduplicated(
    chunk_dir: Path,
    chunk_input: Path,
    chunk_output: Path,
    input_files: tuple[Path, ...],
    *,
    command_builder: EncodeCommandBuilder,
    runner: CommandRunner,
    engine: UpscaleEngine,
    settings: JobSettings,
    chunk_index: int,
    chunk_count: int,
    stage: Callable[[str, int, int, str], None] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[Path, ...]:
    """Upscale only unique frames in a chunk (perceptual when enabled, else exact bytes)."""
    unique_in = chunk_dir / "unique_in"
    unique_out = chunk_dir / "unique_out"
    unique_in.mkdir(parents=True, exist_ok=True)
    unique_out.mkdir(parents=True, exist_ok=True)
    _clear_directory(unique_in)
    _clear_directory(unique_out)

    rep_indices = _perceptual_mapping(
        chunk_dir,
        chunk_input,
        input_files,
        command_builder=command_builder,
        runner=runner,
        settings=settings,
    )

    frame_mapping: list[tuple[Path, str]] = []
    unique_index = 0
    if rep_indices is not None:
        rep_to_name: dict[int, str] = {}
        for idx, src_path in enumerate(input_files):
            rep_idx = rep_indices[idx]
            rep_name = rep_to_name.get(rep_idx)
            if rep_name is None:
                rep_name = f"frame_{unique_index:08d}.{settings.frame_format}"
                rep_to_name[rep_idx] = rep_name
                _link_or_copy(input_files[rep_idx], unique_in / rep_name)
                unique_index += 1
            frame_mapping.append((src_path, rep_name))
    else:
        digest_to_name: dict[bytes, str] = {}
        for src_path in input_files:
            digest = hashlib.blake2b(src_path.read_bytes(), digest_size=16).digest()
            rep_name = digest_to_name.get(digest)
            if rep_name is None:
                rep_name = f"frame_{unique_index:08d}.{settings.frame_format}"
                digest_to_name[digest] = rep_name
                _link_or_copy(src_path, unique_in / rep_name)
                unique_index += 1
            frame_mapping.append((src_path, rep_name))

    skipped = len(input_files) - unique_index
    if log is not None and skipped > 0:
        pct = skipped * 100 / len(input_files)
        log(
            f"Dedup chunk {chunk_index + 1}/{chunk_count}: "
            f"{unique_index}/{len(input_files)} unique ({pct:.0f}% skipped)"
        )
    if stage is not None:
        stage(
            "upscale",
            chunk_index + 1,
            chunk_count,
            f"AI upscaling chunk {chunk_index + 1}/{chunk_count} "
            f"({unique_index}/{len(input_files)} unique)",
        )

    engine.upscale_frames(unique_in, unique_out, settings)
    produced = _frame_files(unique_out, settings.frame_format)
    if len(produced) != unique_index:
        raise UpscaleError(f"Real-ESRGAN produced {len(produced)} frames; expected {unique_index}")

    reconstructed: list[Path] = []
    for src_path, rep_name in frame_mapping:
        dst_path = chunk_output / src_path.name
        _link_or_copy(unique_out / rep_name, dst_path)
        reconstructed.append(dst_path)
    return tuple(reconstructed)


def _perceptual_mapping(
    chunk_dir: Path,
    chunk_input: Path,
    input_files: tuple[Path, ...],
    *,
    command_builder: EncodeCommandBuilder,
    runner: CommandRunner,
    settings: JobSettings,
) -> list[int] | None:
    """Compute perceptual duplicate mapping via 32x18 FFmpeg thumbnails, or None to fall back."""
    if settings.dedup_threshold <= 0.0 or len(input_files) < 2:
        return None
    raw_thumbs = chunk_dir / "thumbs.raw"
    frame_pattern = chunk_input / f"frame_%08d.{settings.frame_format}"
    result = runner.run(command_builder.build_extract_thumbnails(frame_pattern, raw_thumbs))
    if not result.ok or not raw_thumbs.is_file():
        return None
    data = raw_thumbs.read_bytes()
    raw_thumbs.unlink(missing_ok=True)
    expected_len = len(input_files) * THUMB_BYTES
    if len(data) != expected_len:
        return None
    thumbs = [data[i : i + THUMB_BYTES] for i in range(0, expected_len, THUMB_BYTES)]
    return group_unique_indices(thumbs, mad_threshold=settings.dedup_threshold)


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        dst.hardlink_to(src)
    except OSError:
        dst.write_bytes(src.read_bytes())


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
