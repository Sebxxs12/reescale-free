"""Command line interface and composition root.

This is the only module that creates real adapters and hands them to the
use cases in ``app/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .adapters.ffprobe import FFprobeAdapter, FFprobeError
from .adapters.idet import FFmpegIdetAdapter, ScanDetectionError
from .adapters.runner import SubprocessRunner
from .adapters.tools import PathToolLocator
from .app.doctor import format_report, run_doctor
from .app.probe import ProbeError, format_media_info, media_info_to_dict, probe_media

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
IMPLEMENTED = frozenset({"doctor", "probe"})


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

    phase = SUBCOMMANDS[args.command][1]
    print(
        f"'{args.command}' is not implemented yet (planned for Phase {phase}).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
