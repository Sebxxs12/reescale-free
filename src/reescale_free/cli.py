"""Command line interface and composition root.

This is the only module that creates real adapters and hands them to the
use cases in ``app/``.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from . import __version__
from .adapters.runner import SubprocessRunner
from .adapters.tools import PathToolLocator
from .app.doctor import format_report, run_doctor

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
IMPLEMENTED = frozenset({"doctor"})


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "doctor":
        return _cmd_doctor(args)

    phase = SUBCOMMANDS[args.command][1]
    print(
        f"'{args.command}' is not implemented yet (planned for Phase {phase}).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
