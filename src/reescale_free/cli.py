"""Command line interface and composition root.

This is the only module that creates real adapters and hands them to the
use cases in ``app/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from . import __version__
from .adapters.disk import DiskSpaceChecker as DiskSpaceCheckerAdapter
from .adapters.downloader import UrllibFileDownloader
from .adapters.ffmpeg import (
    FFmpegCommandBuilder,
    FFmpegCommandError,
    FFmpegLabImageBuilder,
    detect_ffmpeg_filters,
)
from .adapters.ffprobe import FFprobeAdapter, FFprobeError
from .adapters.idet import FFmpegIdetAdapter, ScanDetectionError
from .adapters.realesrgan import RealESRGANDiagnostics, RealESRGANEngine, RealESRGANError
from .adapters.rife import RIFEError, RIFEInterpolator
from .adapters.runner import SubprocessRunner
from .adapters.state_json import JSONStateStore, StateStoreError
from .adapters.tools import PathToolLocator
from .adapters.userdata import engine_dir
from .app.batch import (
    BatchError,
    batch_upscale,
    format_batch_summary,
)
from .app.doctor import format_report, run_doctor
from .app.engine import resolve_engine
from .app.installer import InstallError, install_realesrgan
from .app.lab import LabError, run_lab
from .app.probe import ProbeError, format_media_info, media_info_to_dict, probe_media
from .app.quality import (
    QualityError,
    build_compare_command,
    build_metric_command,
    run_quality_command,
)
from .app.upscale import UpscaleError, upscale_lanczos, upscale_realesrgan
from .config.engines import realesrgan_release_for
from .config.profiles import ConfigError, resolve_settings
from .domain.lab import parse_crop, parse_variants
from .domain.models import ENGINE_AUTO, SCALE_AUTO, JobSettings

PROG = "reescale-free"
REALESRGAN_ENV = "REESCALE_REALESRGAN"
REALESRGAN_BINARY = "realesrgan-ncnn-vulkan"
RIFE_ENV = "REESCALE_RIFE"
RIFE_BINARY = "rife-ncnn-vulkan"

# Subcommand name -> (help text, phase in which it gets implemented)
SUBCOMMANDS: dict[str, tuple[str, int]] = {
    "doctor": ("Check that FFmpeg and Real-ESRGAN are available", 1),
    "probe": ("Inspect a media file", 2),
    "upscale": ("Upscale a single file", 3),
    "batch": ("Upscale every file in a folder", 7),
    "compare": ("Compare two videos", 8),
    "lab": ("Render a synchronized zoomed A/B comparison across variants", 8),
    "install-engine": ("Download and verify the official Real-ESRGAN AI engine", 8),
    "gui": ("Open the desktop upscaler window", 10),
}
IMPLEMENTED = frozenset(
    {"doctor", "probe", "upscale", "batch", "compare", "lab", "install-engine", "gui"}
)


def _scale_arg(value: str) -> int:
    """Parse ``--scale``: ``auto`` or one of the model factors 2, 3, 4."""
    if value == "auto":
        return SCALE_AUTO
    try:
        scale = int(value)
    except ValueError:
        scale = 0
    if scale not in (2, 3, 4):
        raise argparse.ArgumentTypeError("scale must be auto, 2, 3 or 4")
    return scale


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Free, open-source anime video upscaler (FFmpeg + Real-ESRGAN).",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (help_text, _phase) in SUBCOMMANDS.items():
        command = sub.add_parser(name, help=help_text, description=help_text)
        if name == "doctor":
            command.add_argument(
                "--realesrgan-path",
                metavar="PATH",
                help=f"path to realesrgan-ncnn-vulkan (or set {REALESRGAN_ENV})",
            )
            command.add_argument(
                "--gpu", type=int, default=0, help="GPU id for the AI smoke test (default: 0)"
            )
            command.add_argument(
                "--no-gpu-test",
                action="store_true",
                help="skip the one-image Real-ESRGAN smoke test",
            )
        elif name == "probe":
            command.add_argument("file", type=Path, help="input media file")
            command.add_argument("--json", action="store_true", help="print machine-readable JSON")
        elif name == "upscale":
            command.add_argument("file", type=Path, help="input media file")
            command.add_argument("-o", "--output", required=True, type=Path, help="output video")
            command.add_argument(
                "--engine",
                choices=(ENGINE_AUTO, "realesrgan", "lanczos"),
                default=ENGINE_AUTO,
                help=(
                    "upscaling engine (default: auto = Real-ESRGAN if installed, otherwise "
                    "Lanczos, which only resizes and adds no detail)"
                ),
            )
            command.add_argument(
                "--realesrgan-path",
                metavar="PATH",
                help=f"path to {REALESRGAN_BINARY} (or set {REALESRGAN_ENV})",
            )
            command.add_argument("--target", type=int, default=1080, help="output height")
            command.add_argument(
                "--model",
                default="realesr-animevideov3",
                help="Real-ESRGAN model (default: realesr-animevideov3)",
            )
            command.add_argument(
                "--scale",
                type=_scale_arg,
                default=SCALE_AUTO,
                metavar="{auto,2,3,4}",
                help=(
                    "Real-ESRGAN model scale (default: auto = smallest factor that reaches "
                    "the target height, e.g. 3 for a 360p source going to 1080p)"
                ),
            )
            command.add_argument("--gpu", type=int, default=0, help="Real-ESRGAN GPU id")
            command.add_argument(
                "--tile-size",
                type=int,
                default=0,
                help="Real-ESRGAN tile size (0 lets the engine choose)",
            )
            command.add_argument(
                "--frame-format",
                choices=("png", "jpg"),
                default="png",
                help="temporary frame format (default: png)",
            )
            command.add_argument(
                "--chunk-size",
                type=int,
                default=1000,
                help="frames to process per resumable chunk (default: 1000)",
            )
            command.add_argument(
                "--dedup",
                action="store_true",
                help="skip upscaling duplicate frames within each chunk (2x-3x faster on anime)",
            )
            command.add_argument(
                "--dedup-threshold",
                type=float,
                default=0.8,
                help="perceptual MAD threshold (0 = exact bytes only; default: 0.8)",
            )
            command.add_argument(
                "--resume",
                action="store_true",
                help="continue from a matching .reescale_state.json state",
            )
            command.add_argument(
                "--deinterlace",
                choices=("auto", "off", "force"),
                default="auto",
                help="pre-processing mode (default: auto)",
            )
            command.add_argument(
                "--denoise",
                nargs="?",
                const="light",
                default="off",
                choices=("off", "light", "medium", "strong", "auto"),
                help=(
                    "pre-upscale denoise/deblock level (bare --denoise = light; "
                    "auto enables medium + deband for <400 kb/s or <=480p sources)"
                ),
            )
            command.add_argument(
                "--deband",
                action="store_true",
                help="apply light debanding after upscaling before the 10-bit encode",
            )
            command.add_argument(
                "--color-matrix",
                choices=("auto", "bt601", "bt709"),
                default="auto",
                help=(
                    "source YUV colour matrix (default: auto = bt601 for untagged <=576p, "
                    "bt709 otherwise; output is always tagged bt709)"
                ),
            )
            command.add_argument(
                "--codec",
                choices=("libx265", "libx264", "hevc_nvenc", "h264_nvenc"),
                default="libx265",
                help="video encoder (default: libx265; hevc_nvenc uses NVIDIA GPU ~3x faster)",
            )
            command.add_argument("--crf", type=int, default=20, help="constant quality value")
            command.add_argument("--dry-run", action="store_true", help="print the command only")
            command.add_argument("--force", action="store_true", help="replace an existing output")
            command.add_argument(
                "--preview-start",
                type=float,
                default=0,
                help="start preview at this timestamp in seconds",
            )
            command.add_argument(
                "--preview-seconds",
                type=float,
                default=None,
                help="limit the upscale to a short preview of this many seconds",
            )
            command.add_argument(
                "--interpolation",
                choices=("off", "rife"),
                default="off",
                help="frame interpolation engine (Real-ESRGAN only)",
            )
            command.add_argument(
                "--interpolation-scale",
                type=int,
                choices=(2, 3, 4),
                default=2,
                help="interpolated frame multiplier",
            )
            command.add_argument(
                "--rife-model",
                default="rife-v4",
                help="RIFE NCNN Vulkan model",
            )
            command.add_argument(
                "--rife-path",
                metavar="PATH",
                help=f"path to {RIFE_BINARY} (or set {RIFE_ENV})",
            )
            command.add_argument(
                "--temporal-tta",
                action="store_true",
                help="enable RIFE temporal TTA for consistency",
            )
        elif name == "batch":
            command.add_argument("directory", type=Path, help="input directory")
            command.add_argument("-o", "--out", required=True, type=Path, help="output directory")
            command.add_argument(
                "--pattern",
                action="append",
                help="glob pattern for input files; repeat as needed",
            )
            command.add_argument(
                "--profile",
                choices=("dvd-anime", "web-anime", "web-anime-compressed", "fast", "quality"),
                help="named settings profile",
            )
            command.add_argument("--config", type=Path, help="TOML configuration file")
            command.add_argument(
                "--engine",
                choices=(ENGINE_AUTO, "realesrgan", "lanczos"),
                default=None,
                help="upscaling engine (auto uses Real-ESRGAN when installed)",
            )
            command.add_argument("--target", type=int, default=None, help="output height")
            command.add_argument("--model", default=None, help="Real-ESRGAN model")
            command.add_argument(
                "--scale",
                type=_scale_arg,
                default=None,
                metavar="{auto,2,3,4}",
                help="Real-ESRGAN model scale (auto fits the target height)",
            )
            command.add_argument("--gpu", type=int, default=None, help="GPU id")
            command.add_argument("--tile-size", type=int, default=None)
            command.add_argument(
                "--frame-format",
                choices=("png", "jpg"),
                default=None,
            )
            command.add_argument("--chunk-size", type=int, default=None)
            command.add_argument(
                "--deinterlace",
                choices=("auto", "off", "force"),
                default=None,
            )
            command.add_argument(
                "--denoise",
                nargs="?",
                const="light",
                default=None,
                choices=("off", "light", "medium", "strong", "auto"),
            )
            command.add_argument("--deband", action="store_true", default=None)
            command.add_argument(
                "--color-matrix",
                choices=("auto", "bt601", "bt709"),
                default=None,
            )
            command.add_argument(
                "--codec",
                choices=("libx265", "libx264", "hevc_nvenc", "h264_nvenc"),
                default=None,
            )
            command.add_argument("--crf", type=int, default=None)
            command.add_argument(
                "--realesrgan-path",
                metavar="PATH",
                help=f"path to {REALESRGAN_BINARY} (or set {REALESRGAN_ENV})",
            )
            command.add_argument("--resume", action="store_true")
            command.add_argument("--force", action="store_true", help="replace existing outputs")
        elif name == "compare":
            command.add_argument("first", type=Path, help="first video")
            command.add_argument("second", type=Path, help="second video")
            command.add_argument(
                "-o", "--output", required=True, type=Path, help="comparison video"
            )
            command.add_argument("--timestamp", type=float, default=0, help="sample timestamp")
            command.add_argument("--duration", type=float, default=5, help="sample duration")
            command.add_argument(
                "--metric", choices=("psnr", "ssim"), help="print one quality metric"
            )
            command.add_argument("--force", action="store_true", help="replace existing output")
        elif name == "lab":
            command.add_argument("file", type=Path, help="input media file")
            command.add_argument(
                "--at",
                type=float,
                default=0.0,
                help="timestamp in seconds to extract and compare (default: 0)",
            )
            command.add_argument(
                "--crop",
                default=None,
                help="source-space crop region WxH+X+Y (default: centered 25%% region)",
            )
            command.add_argument(
                "--variants",
                default="lanczos,animevideov3",
                help="comma-separated variants (lanczos, animevideov3, x4plus-anime, x4plus)",
            )
            command.add_argument(
                "--clip-seconds",
                type=float,
                default=3.0,
                help="short clip duration rendered per variant in seconds (default: 3.0)",
            )
            command.add_argument("--target", type=int, default=1080, help="output height")
            command.add_argument(
                "--zoom",
                type=int,
                default=2,
                help="nearest-neighbour zoom multiplier for crops (default: 2)",
            )
            command.add_argument(
                "-o",
                "--out",
                type=Path,
                default=Path("lab"),
                help="output directory for PNGs, comparison.png and index.html (default: lab)",
            )
            command.add_argument("--gpu", type=int, default=0, help="Real-ESRGAN GPU id")
            command.add_argument("--tile-size", type=int, default=0, help="Real-ESRGAN tile size")
            command.add_argument(
                "--deinterlace",
                choices=("auto", "off", "force"),
                default="auto",
                help="pre-processing mode (default: auto)",
            )
            command.add_argument(
                "--denoise",
                nargs="?",
                const="light",
                default="off",
                choices=("off", "light", "medium", "strong", "auto"),
                help="pre-upscale denoise/deblock level",
            )
            command.add_argument(
                "--deband",
                action="store_true",
                help="apply light debanding after upscaling",
            )
            command.add_argument(
                "--realesrgan-path",
                metavar="PATH",
                help=f"path to {REALESRGAN_BINARY} (or set {REALESRGAN_ENV})",
            )
        elif name == "install-engine":
            command.add_argument(
                "-y",
                "--yes",
                action="store_true",
                help="skip interactive confirmation prompt",
            )
            command.add_argument(
                "--dest",
                type=Path,
                default=None,
                help="destination folder (default: user data dir searched automatically)",
            )
    return parser


def _cmd_doctor(args: argparse.Namespace) -> int:
    realesrgan = args.realesrgan_path or os.environ.get(REALESRGAN_ENV)
    runner = SubprocessRunner()
    report = run_doctor(
        runner,
        PathToolLocator(),
        realesrgan_path=realesrgan,
        platform=sys.platform,
        ai_diagnostics=RealESRGANDiagnostics(runner),
        gpu_id=args.gpu,
        smoke_test=not args.no_gpu_test,
        data_dir=str(engine_dir(REALESRGAN_BINARY)),
    )
    print(format_report(report))
    return 0 if report.ok else 1


def _cmd_probe(args: argparse.Namespace) -> int:
    try:
        runner = SubprocessRunner()
        locator = PathToolLocator()
        ffprobe = locator.which("ffprobe")
        if ffprobe is None:
            raise ProbeError("ffprobe was not found on PATH; run `reescale-free doctor` for help.")
        ffmpeg = locator.which("ffmpeg")
        if ffmpeg is None:
            raise ProbeError("ffmpeg was not found on PATH; run `reescale-free doctor` for help.")
        info = probe_media(
            args.file,
            FFprobeAdapter(runner, ffprobe),
            FFmpegIdetAdapter(runner, ffmpeg),
        )
    except (ProbeError, FFprobeError, ScanDetectionError) as exc:
        print(f"probe: {exc}", file=sys.stderr)
        return 1
    output = media_info_to_dict(info) if args.json else format_media_info(info)
    print(json.dumps(output, indent=2) if args.json else output)
    return 0


def _cmd_upscale(args: argparse.Namespace) -> int:
    try:
        runner = SubprocessRunner()
        locator = PathToolLocator()
        ffprobe = locator.which("ffprobe")
        if ffprobe is None:
            raise UpscaleError(
                "ffprobe was not found on PATH; run `reescale-free doctor` for help."
            )
        ffmpeg = locator.which("ffmpeg")
        if ffmpeg is None:
            raise UpscaleError("ffmpeg was not found on PATH; run `reescale-free doctor` for help.")
        choice = resolve_engine(
            args.engine,
            locator,
            binary_name=REALESRGAN_BINARY,
            env_var=REALESRGAN_ENV,
            explicit_path=args.realesrgan_path,
            env_path=os.environ.get(REALESRGAN_ENV),
        )
        print(choice.message, file=sys.stderr)
        settings = JobSettings(
            target_height=args.target,
            engine=choice.engine,
            model=args.model,
            scale=args.scale,
            codec=args.codec,
            crf=args.crf,
            deinterlace=args.deinterlace,
            denoise=args.denoise,
            deband=args.deband,
            color_matrix=args.color_matrix,
            gpu_id=args.gpu,
            tile_size=args.tile_size,
            frame_format=args.frame_format,
            chunk_size=args.chunk_size,
            dedup=args.dedup,
            dedup_threshold=args.dedup_threshold,
            interpolation=args.interpolation,
            interpolation_scale=args.interpolation_scale,
            rife_model=args.rife_model,
            temporal_tta=args.temporal_tta,
        )
        reader = FFprobeAdapter(runner, ffprobe)
        scan_detector = FFmpegIdetAdapter(runner, ffmpeg)
        available_filters = (
            detect_ffmpeg_filters(runner, ffmpeg)
            if settings.denoise in {"strong", "auto"} or settings.deband
            else None
        )
        command_builder = FFmpegCommandBuilder(ffmpeg, available_filters=available_filters)
        commands: tuple[tuple[str, ...], ...]
        if choice.engine == "lanczos":
            commands = (
                upscale_lanczos(
                    args.file,
                    args.output,
                    settings,
                    reader=reader,
                    scan_detector=scan_detector,
                    command_builder=command_builder,
                    runner=runner,
                    force=args.force,
                    dry_run=args.dry_run,
                    preview_start=args.preview_start,
                    preview_seconds=args.preview_seconds,
                    log=lambda message: print(message, file=sys.stderr),
                ),
            )
        else:
            realesrgan = choice.realesrgan_path
            if realesrgan is None:
                raise UpscaleError(
                    f"{REALESRGAN_BINARY} was not found on PATH; "
                    f"use --realesrgan-path or set {REALESRGAN_ENV}."
                )
            started = time.monotonic()

            def report_progress(done: int, total: int) -> None:
                elapsed = max(time.monotonic() - started, 0.001)
                fps = done / elapsed
                remaining = max(total - done, 0)
                eta_s = remaining / fps if fps > 0 else 0
                print(
                    f"Progress: {done}/{total} frames (ETA {eta_s:.0f}s)",
                    file=sys.stderr,
                )

            interpolator = None
            if settings.interpolation == "rife":
                rife = args.rife_path or os.environ.get(RIFE_ENV) or locator.which(RIFE_BINARY)
                if rife is None:
                    raise UpscaleError(
                        f"{RIFE_BINARY} was not found on PATH; use --rife-path or set {RIFE_ENV}."
                    )
                interpolator = RIFEInterpolator(runner, rife)

            commands = upscale_realesrgan(
                args.file,
                args.output,
                settings,
                reader=reader,
                scan_detector=scan_detector,
                command_builder=command_builder,
                engine=RealESRGANEngine(runner, realesrgan),
                runner=runner,
                force=args.force,
                dry_run=args.dry_run,
                resume=args.resume,
                state_store=JSONStateStore(args.output.parent / ".reescale_state.json"),
                disk_checker=DiskSpaceCheckerAdapter(),
                progress=report_progress,
                interpolator=interpolator,
                log=lambda message: print(message, file=sys.stderr),
                preview_start=args.preview_start,
                preview_seconds=args.preview_seconds,
            )
    except (
        OSError,
        UpscaleError,
        RealESRGANError,
        ProbeError,
        FFprobeError,
        ScanDetectionError,
        FFmpegCommandError,
        StateStoreError,
        RIFEError,
    ) as exc:
        print(f"upscale: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            "upscale: interrupted; use --resume to continue from completed chunks",
            file=sys.stderr,
        )
        return 130

    if args.dry_run:
        if len(commands) == 1:
            print(format_command(commands[0]))
        else:
            print("\n".join(format_command(command) for command in commands))
    else:
        print(f"Created {args.output}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    try:
        settings = resolve_settings(
            {
                "target_height": args.target,
                "engine": args.engine,
                "model": args.model,
                "scale": args.scale,
                "gpu_id": args.gpu,
                "tile_size": args.tile_size,
                "frame_format": args.frame_format,
                "chunk_size": args.chunk_size,
                "deinterlace": args.deinterlace,
                "denoise": args.denoise,
                "deband": args.deband,
                "color_matrix": args.color_matrix,
                "codec": args.codec,
                "crf": args.crf,
            },
            config_path=args.config,
            profile=args.profile,
        )
        runner = SubprocessRunner()
        locator = PathToolLocator()
        ffprobe = locator.which("ffprobe")
        ffmpeg = locator.which("ffmpeg")
        if ffprobe is None:
            raise BatchError("ffprobe was not found on PATH; run `reescale-free doctor` for help.")
        if ffmpeg is None:
            raise BatchError("ffmpeg was not found on PATH; run `reescale-free doctor` for help.")

        choice = resolve_engine(
            settings.engine,
            locator,
            binary_name=REALESRGAN_BINARY,
            env_var=REALESRGAN_ENV,
            explicit_path=args.realesrgan_path,
            env_path=os.environ.get(REALESRGAN_ENV),
        )
        print(choice.message, file=sys.stderr)
        settings = replace(settings, engine=choice.engine)
        realesrgan = choice.realesrgan_path
        if settings.engine == "realesrgan" and realesrgan is None:
            raise BatchError(
                f"{REALESRGAN_BINARY} was not found on PATH; "
                f"use --realesrgan-path or set {REALESRGAN_ENV}."
            )

        reader = FFprobeAdapter(runner, ffprobe)
        detector = FFmpegIdetAdapter(runner, ffmpeg)
        available_filters = (
            detect_ffmpeg_filters(runner, ffmpeg)
            if settings.denoise in {"strong", "auto"} or settings.deband
            else None
        )
        builder = FFmpegCommandBuilder(ffmpeg, available_filters=available_filters)

        def processor(source: Path, output: Path) -> None:
            if settings.engine == "lanczos":
                upscale_lanczos(
                    source,
                    output,
                    settings,
                    reader=reader,
                    scan_detector=detector,
                    command_builder=builder,
                    runner=runner,
                    force=args.force,
                )
            else:
                assert realesrgan is not None
                upscale_realesrgan(
                    source,
                    output,
                    settings,
                    reader=reader,
                    scan_detector=detector,
                    command_builder=builder,
                    engine=RealESRGANEngine(runner, realesrgan),
                    runner=runner,
                    force=args.force,
                    resume=args.resume,
                    state_store=JSONStateStore(output.parent / ".reescale_state.json"),
                    disk_checker=DiskSpaceCheckerAdapter(),
                )

        succeeded, failed, skipped = batch_upscale(
            args.directory,
            args.out,
            patterns=args.pattern,
            force=args.force,
            processor=processor,
        )
    except (
        OSError,
        BatchError,
        ConfigError,
        UpscaleError,
        RealESRGANError,
        ProbeError,
        FFprobeError,
        ScanDetectionError,
        FFmpegCommandError,
        StateStoreError,
    ) as exc:
        print(f"batch: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("batch: interrupted", file=sys.stderr)
        return 130

    print(format_batch_summary(succeeded, failed, skipped))
    return 1 if failed else 0


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        runner = SubprocessRunner()
        ffmpeg = PathToolLocator().which("ffmpeg")
        if ffmpeg is None:
            raise QualityError("ffmpeg was not found on PATH; run `reescale-free doctor` for help.")
        compare_command = build_compare_command(
            ffmpeg,
            args.first,
            args.second,
            args.output,
            timestamp=args.timestamp,
            duration=args.duration,
            force=args.force,
        )
        run_quality_command(
            runner,
            compare_command,
            failure="comparison encode failed",
        )
        if args.metric is not None:
            metric_command = build_metric_command(
                ffmpeg,
                args.first,
                args.second,
                args.metric,
            )
            output = run_quality_command(
                runner,
                metric_command,
                failure=f"{args.metric.upper()} calculation failed",
            )
            print(output or f"{args.metric.upper()} metric completed")
    except (OSError, QualityError) as exc:
        print(f"compare: {exc}", file=sys.stderr)
        return 1
    print(f"Created {args.output}")
    return 0


def _cmd_lab(args: argparse.Namespace) -> int:
    try:
        variants = parse_variants(args.variants)
        crop = parse_crop(args.crop) if args.crop is not None else None
        runner = SubprocessRunner()
        locator = PathToolLocator()
        ffprobe = locator.which("ffprobe")
        ffmpeg = locator.which("ffmpeg")
        if ffprobe is None:
            raise LabError("ffprobe was not found on PATH; run `reescale-free doctor` for help.")
        if ffmpeg is None:
            raise LabError("ffmpeg was not found on PATH; run `reescale-free doctor` for help.")

        realesrgan_spec = (
            args.realesrgan_path or os.environ.get(REALESRGAN_ENV) or REALESRGAN_BINARY
        )
        realesrgan_path = locator.which(realesrgan_spec)
        engine = RealESRGANEngine(runner, realesrgan_path) if realesrgan_path is not None else None

        available_filters = (
            detect_ffmpeg_filters(runner, ffmpeg)
            if args.denoise in {"strong", "auto"} or args.deband
            else None
        )
        result = run_lab(
            args.file,
            args.out,
            at=args.at,
            variants=variants,
            reader=FFprobeAdapter(runner, ffprobe),
            scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
            command_builder=FFmpegCommandBuilder(ffmpeg, available_filters=available_filters),
            lab_builder=FFmpegLabImageBuilder(ffmpeg),
            runner=runner,
            engine=engine,
            crop=crop,
            clip_seconds=args.clip_seconds,
            target_height=args.target,
            zoom=args.zoom,
            gpu_id=args.gpu,
            tile_size=args.tile_size,
            deinterlace=args.deinterlace,
            denoise=args.denoise,
            deband=args.deband,
            log=lambda message: print(message, file=sys.stderr),
        )
    except (
        OSError,
        ValueError,
        LabError,
        UpscaleError,
        RealESRGANError,
        ProbeError,
        FFprobeError,
        ScanDetectionError,
        FFmpegCommandError,
    ) as exc:
        print(f"lab: {exc}", file=sys.stderr)
        return 1
    print(f"Comparison sheet: {result.comparison_png}")
    print(f"Split viewer:     {result.html_path}")
    return 0


def _cmd_install_engine(args: argparse.Namespace) -> int:
    try:
        release = realesrgan_release_for(sys.platform)
    except ValueError as exc:
        print(f"install-engine: {exc}", file=sys.stderr)
        return 1

    default_dir = engine_dir(REALESRGAN_BINARY)
    dest = args.dest or default_dir
    if dest is None:
        print("install-engine: could not determine user data directory", file=sys.stderr)
        return 1

    size_mib = release.size_bytes / (1024 * 1024)
    print(f"Engine:      {release.name} {release.version} ({release.platform})")
    print(f"URL:         {release.url}")
    print(f"Size:        {size_mib:.1f} MiB ({release.size_bytes:,} bytes)")
    print(f"SHA-256:     {release.sha256}")
    print(f"Destination: {dest}")

    if not args.yes:
        try:
            answer = input("Proceed with download and installation? [y/N]: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in {"y", "yes", "s", "si", "sí"}:
            print("Cancelled.")
            return 0

    def report(done: int, total: int) -> None:
        expected = total or release.size_bytes
        pct = min(100, round(done * 100 / max(expected, 1)))
        print(f"\rDownloading: {pct:3d}% ({done / 1024 / 1024:.1f} MiB)", end="", file=sys.stderr)

    try:
        exe_path = install_realesrgan(
            release,
            dest,
            downloader=UrllibFileDownloader(),
            progress=report,
        )
    except InstallError as exc:
        print(file=sys.stderr)
        print(f"install-engine: {exc}", file=sys.stderr)
        return 1

    print(file=sys.stderr)
    print(f"Installed: {exe_path}")
    print("Run `reescale-free doctor` to verify GPU acceleration.")
    return 0


def format_command(command: Sequence[str]) -> str:
    """Render a command for display without using it for process execution."""
    if os.name == "nt":
        return subprocess.list2cmdline(list(command))
    return shlex.join(command)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "probe":
        return _cmd_probe(args)
    if args.command == "upscale":
        return _cmd_upscale(args)
    if args.command == "batch":
        return _cmd_batch(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "lab":
        return _cmd_lab(args)
    if args.command == "install-engine":
        return _cmd_install_engine(args)
    if args.command == "gui":
        try:
            from .gui import main as gui_main
        except ImportError:
            print(
                'gui: PySide6 is not installed; install it with `pip install -e ".[gui]"`',
                file=sys.stderr,
            )
            return 1
        return gui_main()

    phase = SUBCOMMANDS[args.command][1]
    print(
        f"'{args.command}' is not implemented yet (planned for Phase {phase}).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
