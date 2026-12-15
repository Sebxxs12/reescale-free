"""Command line interface for reescale_free (Phase 0 skeleton)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__

PROG = "reescale-free"

# Subcommand name -> (help text, phase in which it gets implemented)
SUBCOMMANDS: dict[str, tuple[str, int]] = {
    "doctor": ("Check that FFmpeg and Real-ESRGAN are available", 1),
    "probe": ("Inspect a media file", 2),
    "upscale": ("Upscale a single file", 3),
    "batch": ("Upscale every file in a folder", 7),
    "compare": ("Compare two videos", 8),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Free, open-source anime video upscaler (FFmpeg + Real-ESRGAN).",
    )
    parser.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (help_text, _phase) in SUBCOMMANDS.items():
        sub.add_parser(name, help=help_text, description=help_text)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    phase = SUBCOMMANDS[args.command][1]
    print(
        f"'{args.command}' is not implemented yet (planned for Phase {phase}).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
