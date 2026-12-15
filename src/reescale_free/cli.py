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
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .adapters.ffmpeg import FFmpegCommandBuilder, FFmpegCommandError
from .adapters.ffprobe import FFprobeAdapter, FFprobeError
from .adapters.idet import FFmpegIdetAdapter, ScanDetectionError
from .adapters.runner import SubprocessRunner
from .adapters.tools import PathToolLocator
from .app.doctor import format_report, run_doctor
from .app.probe import ProbeError, format_media_info, media_info_to_dict, probe_media
from .app.upscale import UpscaleError, upscale_lanczos
from .domain.models import JobSettings

PROG = "reescale-free"
REALESRGAN_ENV = "REESCALE_REALESRGAN"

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
                choices=("lanczos",),
                default="lanczos",
                help="upscaling engine (default: lanczos)",
            )
            command.add_argument("--target", type=int, default=1080, help="output height")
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
        command = upscale_lanczos(
            args.file,
            args.output,
            JobSettings(
                target_height=args.target,
                engine=args.engine,
                codec=args.codec,
                crf=args.crf,
                deinterlace=args.deinterlace,
                denoise=args.denoise,
            ),
            reader=FFprobeAdapter(runner, ffprobe),
            scan_detector=FFmpegIdetAdapter(runner, ffmpeg),
            command_builder=FFmpegCommandBuilder(ffmpeg),
            runner=runner,
            force=args.force,
            dry_run=args.dry_run,
        )
    except (UpscaleError, ProbeError, FFprobeError, ScanDetectionError, FFmpegCommandError) as exc:
        print(f"upscale: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(format_command(command))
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
