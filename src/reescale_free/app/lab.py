"""Use case: synchronized, zoomed nearest-neighbour A/B comparison lab."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..domain.aspect import target_dimensions
from ..domain.lab import (
    CropRegion,
    LabVariant,
    clip_window,
    default_crop,
    render_lab_html,
    render_label_png,
    scale_crop,
    validate_crop,
)
from ..domain.models import JobSettings
from ..ports import (
    CommandRunner,
    EncodeCommandBuilder,
    LabImageBuilder,
    MediaInfoReader,
    ScanTypeDetector,
    UpscaleEngine,
)
from .probe import probe_media
from .upscale import upscale_lanczos, upscale_realesrgan


class LabError(RuntimeError):
    """Raised when a lab comparison cannot be generated."""


@dataclass(frozen=True)
class LabResult:
    """Artifacts written by :func:`run_lab`."""

    output_dir: Path
    comparison_png: Path
    html_path: Path
    panel_paths: tuple[tuple[str, Path], ...]
    crop: CropRegion
    clip_start: float
    clip_duration: float


def run_lab(
    input_path: Path,
    output_dir: Path,
    *,
    at: float,
    variants: Sequence[LabVariant],
    reader: MediaInfoReader,
    scan_detector: ScanTypeDetector,
    command_builder: EncodeCommandBuilder,
    lab_builder: LabImageBuilder,
    runner: CommandRunner,
    engine: UpscaleEngine | None = None,
    crop: CropRegion | None = None,
    clip_seconds: float = 3.0,
    target_height: int = 1080,
    zoom: int = 2,
    gpu_id: int = 0,
    tile_size: int = 0,
    deinterlace: str = "auto",
    denoise: bool | str = False,
    deband: bool = False,
    log: Callable[[str], None] | None = None,
) -> LabResult:
    """Render short clips for each variant, extract synchronized crops, and build the lab."""
    if not variants:
        raise LabError("at least one variant is required")
    if zoom < 1:
        raise LabError("zoom factor must be at least 1")

    needs_ai = any(v.engine == "realesrgan" for v in variants)
    if needs_ai and engine is None:
        raise LabError(
            "an AI variant was requested, but realesrgan-ncnn-vulkan was not found; "
            "run `reescale-free doctor` or pass --realesrgan-path"
        )

    media_info = probe_media(input_path, reader, scan_detector)
    try:
        clip_start, clip_duration, offset_in_clip = clip_window(
            at, clip_seconds, media_info.duration_s
        )
        src_crop = (
            validate_crop(crop, media_info.width, media_info.height)
            if crop is not None
            else default_crop(media_info.width, media_info.height)
        )
        dst_w, dst_h = target_dimensions(
            media_info.width, media_info.height, media_info.sar, target_height
        )
    except ValueError as exc:
        raise LabError(str(exc)) from exc

    dst_crop = scale_crop(src_crop, media_info.width, media_info.height, dst_w, dst_h)
    panel_size = (dst_crop.width * zoom, dst_crop.height * zoom)

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / ".lab_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    panels: list[tuple[str, Path]] = []
    columns: list[tuple[Path, Path]] = []

    try:
        # 1. Source reference panel at exact timestamp `clip_start + offset_in_clip`
        source_ts = round(clip_start + offset_in_clip, 3)
        source_png = output_dir / "source.png"
        _run_checked(
            runner,
            lab_builder.build_extract_crop(input_path, source_ts, src_crop, panel_size, source_png),
            "extracting source crop failed",
        )
        panels.append(("source", source_png))
        columns.append((_write_label(work_dir, 0, "source", panel_size[0]), source_png))

        # 2. Each variant on the short clip
        for idx, variant in enumerate(variants, start=1):
            if log is not None:
                log(
                    f"Lab: rendering {variant.name} "
                    f"({clip_duration:g}s clip from {clip_start:g}s)..."
                )
            clip_path = work_dir / f"{variant.name}.mkv"
            if variant.engine == "lanczos":
                settings = JobSettings(
                    target_height=target_height,
                    engine="lanczos",
                    codec="libx264",
                    crf=18,
                    deinterlace=deinterlace,
                    denoise=denoise,
                    deband=deband,
                )
                upscale_lanczos(
                    input_path,
                    clip_path,
                    settings,
                    reader=reader,
                    scan_detector=scan_detector,
                    command_builder=command_builder,
                    runner=runner,
                    force=True,
                    preview_start=clip_start,
                    preview_seconds=clip_duration,
                )
            else:
                assert engine is not None
                settings = JobSettings(
                    target_height=target_height,
                    engine="realesrgan",
                    model=variant.model,
                    scale=variant.scale,
                    codec="libx264",
                    crf=18,
                    deinterlace=deinterlace,
                    denoise=denoise,
                    deband=deband,
                    gpu_id=gpu_id,
                    tile_size=tile_size,
                )
                upscale_realesrgan(
                    input_path,
                    clip_path,
                    settings,
                    reader=reader,
                    scan_detector=scan_detector,
                    command_builder=command_builder,
                    engine=engine,
                    runner=runner,
                    force=True,
                    preview_start=clip_start,
                    preview_seconds=clip_duration,
                    log=log,
                )

            panel_png = output_dir / f"{variant.name}.png"
            _run_checked(
                runner,
                lab_builder.build_extract_crop(
                    clip_path, offset_in_clip, dst_crop, panel_size, panel_png
                ),
                f"extracting {variant.name} crop failed",
            )
            panels.append((variant.name, panel_png))
            columns.append((_write_label(work_dir, idx, variant.name, panel_size[0]), panel_png))

        # 3. Compose side-by-side labelled comparison.png
        comparison_png = output_dir / "comparison.png"
        _run_checked(
            runner,
            lab_builder.build_compose_comparison(columns, comparison_png),
            "composing comparison.png failed",
        )

        # 4. Write split-slider index.html
        metadata = (
            f"Source: {input_path.name} ({media_info.width}x{media_info.height}) | "
            f"Timestamp: {source_ts:g}s (clip {clip_start:g}s..{clip_start + clip_duration:g}s) | "
            f"Crop: {src_crop.width}x{src_crop.height}+{src_crop.x}+{src_crop.y} -> "
            f"{target_height}p ({zoom}x nearest-neighbour)"
        )
        html_path = output_dir / "index.html"
        html_path.write_text(
            render_lab_html(
                f"reescale_free lab — {input_path.name}",
                metadata,
                [(name, path.name) for name, path in panels],
            ),
            encoding="utf-8",
        )
    finally:
        _clear_directory(work_dir)
        try:
            work_dir.rmdir()
        except OSError:
            pass

    return LabResult(
        output_dir=output_dir,
        comparison_png=comparison_png,
        html_path=html_path,
        panel_paths=tuple(panels),
        crop=src_crop,
        clip_start=clip_start,
        clip_duration=clip_duration,
    )


def _write_label(work_dir: Path, index: int, text: str, width: int) -> Path:
    label_path = work_dir / f"label_{index:02d}.png"
    label_path.write_bytes(render_label_png(text, width))
    return label_path


def _run_checked(runner: CommandRunner, command: tuple[str, ...], failure: str) -> None:
    result = runner.run(command)
    if not result.ok:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        detail = lines[0] if lines else f"exit code {result.returncode}"
        raise LabError(f"{failure}: {detail}")


def _clear_directory(directory: Path) -> None:
    if not directory.exists():
        return
    for child in sorted(directory.iterdir(), key=lambda path: str(path)):
        if child.is_dir() and not child.is_symlink():
            _clear_directory(child)
            child.rmdir()
        else:
            child.unlink(missing_ok=True)
