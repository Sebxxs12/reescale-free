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
from pathlib import Path

from . import __version__
from .adapters.disk import DiskSpaceChecker as DiskSpaceCheckerAdapter
from .adapters.ffmpeg import FFmpegCommandBuilder, FFmpegCommandError
from .adapters.ffprobe import FFprobeAdapter, FFprobeError
from .adapters.idet import FFmpegIdetAdapter, ScanDetectionError
from .adapters.realesrgan import RealESRGANEngine, RealESRGANError
from .adapters.runner import SubprocessRunner
from .adapters.state_json import JSONStateStore, StateStoreError
from .adapters.tools import PathToolLocator
from .app.doctor import format_report, run_doctor
from .app.probe import ProbeError, format_media_info, media_info_to_dict, probe_media
from .app.upscale import UpscaleError, upscale_lanczos, upscale_realesrgan
from .domain.models import JobSettings

PROG = "reescale-free"
REALESRGAN_ENV = "REESCALE_REALESRGAN"
REALESRGAN_BINARY = "realesrgan-ncnn-vulkan"

# Subcommand name -> (help text, phase in which it gets implemented)
SUBCOMMANDS: dict[str, tuple[str, int]] = {
    "doctor": ("Check that FFmpeg and Real-ESRGAN are available", 1),
    "probe": ("Inspect a media file", 2),
    "upscale": ("Upscale a single file", 3),
    "batch": ("Upscale every file in a folder", 7),
    "compare": ("Compare two videos", 8),
}
IMPLEMENTED = frozenset({"doctor", "probe", "upscale"})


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
        elif name == "probe":
            command.add_argument("file", type=Path, help="input media file")
            command.add_argument("--json", action="store_true", help="print machine-readable JSON")
        elif name == "upscale":
            command.add_argument("file", type=Path, help="input media file")
            command.add_argument("-o", "--output", required=True, type=Path, help="output video")
            command.add_argument(
                "--engine",
                choices=("realesrgan", "lanczos"),
                default="lanczos",
                help="upscaling engine (default: lanczos)",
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
                type=int,
                choices=(2, 3, 4),
                default=2,
                help="Real-ESRGAN model scale (default: 2)",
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
                action="store_true",
                help="apply the light hqdn3d denoiser",
            )
            command.add_argument(
                "--codec",
                choices=("libx265", "libx264"),
                default="libx265",
                help="video encoder (default: libx265)",
            )
            command.add_argument("--crf", type=int, default=20, help="constant quality value")
            command.add_argument("--dry-run", action="store_true", help="print the command only")
            command.add_argument("--force", action="store_true", help="replace an existing output")
    return parser


def _cmd_doctor(args: argparse.Namespace) -> int:
    realesrgan = args.realesrgan_path or os.environ.get(REALESRGAN_ENV)
    report = run_doctor(
        SubprocessRunner(),
        PathToolLocator(),
        realesrgan_path=realesrgan,
        platform=sys.platform,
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
        settings = JobSettings(
            target_height=args.target,
            engine=args.engine,
            model=args.model,
            scale=args.scale,
            codec=args.codec,
            crf=args.crf,
            deinterlace=args.deinterlace,
            denoise=args.denoise,
            gpu_id=args.gpu,
            tile_size=args.tile_size,
            frame_format=args.frame_format,
            chunk_size=args.chunk_size,
        )
        reader = FFprobeAdapter(runner, ffprobe)
        scan_detector = FFmpegIdetAdapter(runner, ffmpeg)
        command_builder = FFmpegCommandBuilder(ffmpeg)
        commands: tuple[tuple[str, ...], ...]
        if args.engine == "lanczos":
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
                ),
            )
        else:
            realesrgan = (
                args.realesrgan_path
                or os.environ.get(REALESRGAN_ENV)
                or locator.which(REALESRGAN_BINARY)
            )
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

    phase = SUBCOMMANDS[args.command][1]
    print(
        f"'{args.command}' is not implemented yet (planned for Phase {phase}).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
