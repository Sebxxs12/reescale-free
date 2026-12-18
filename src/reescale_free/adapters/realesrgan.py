"""Real-ESRGAN NCNN Vulkan frame upscaling adapter."""

from __future__ import annotations

import struct
import tempfile
import time
import zlib
from collections.abc import Sequence
from pathlib import Path

from ..domain.models import JobSettings
from ..domain.tooling import (
    SMOKE_TEST_SCALE,
    SMOKE_TEST_SIZE,
    SmokeTestResult,
    parse_ncnn_devices,
)
from ..ports import CommandRunner

SUPPORTED_MODELS = frozenset(
    {
        "realesr-animevideov3",
        "realesrgan-x4plus",
        "realesrgan-x4plus-anime",
        "realesrnet-x4plus",
    }
)
SUPPORTED_SCALES = frozenset({2, 3, 4})
SUPPORTED_FRAME_FORMATS = frozenset({"png", "jpg"})


class RealESRGANError(RuntimeError):
    """Raised when Real-ESRGAN cannot upscale the requested frames."""


class RealESRGANEngine:
    """Run the external Real-ESRGAN NCNN Vulkan executable."""

    name = "realesrgan"

    def __init__(self, runner: CommandRunner, executable: str) -> None:
        self._runner = runner
        self._executable = executable

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        if settings.model not in SUPPORTED_MODELS:
            supported = ", ".join(sorted(SUPPORTED_MODELS))
            raise RealESRGANError(f"model must be one of: {supported}")
        if settings.scale not in SUPPORTED_SCALES:
            supported = ", ".join(str(scale) for scale in sorted(SUPPORTED_SCALES))
            raise RealESRGANError(f"scale must be one of: {supported}")
        if settings.gpu_id < 0:
            raise RealESRGANError("GPU id must be zero or greater")
        if settings.tile_size < 0:
            raise RealESRGANError("tile size must be zero or greater")
        if settings.frame_format not in SUPPORTED_FRAME_FORMATS:
            supported = ", ".join(sorted(SUPPORTED_FRAME_FORMATS))
            raise RealESRGANError(f"frame format must be one of: {supported}")

        return (
            self._executable,
            "-i",
            str(src),
            "-o",
            str(dst),
            "-n",
            settings.model,
            "-s",
            str(settings.scale),
            "-f",
            settings.frame_format,
            "-g",
            str(settings.gpu_id),
            "-t",
            str(settings.tile_size),
        )

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        result = self._runner.run(self.build_command(src, dst, settings))
        if not result.ok:
            detail = result.stderr.strip().splitlines()
            message = detail[0] if detail else f"exit code {result.returncode}"
            raise RealESRGANError(f"Real-ESRGAN failed: {message}")


class RealESRGANDiagnostics:
    """Checks a Real-ESRGAN installation: model files and a real one-image GPU run."""

    def __init__(self, runner: CommandRunner) -> None:
        self._runner = runner

    def missing_model_files(self, executable: str, files: Sequence[str]) -> tuple[str, ...]:
        models = Path(executable).parent / "models"
        return tuple(name for name in files if not (models / name).is_file())

    def smoke_test(self, executable: str, *, gpu_id: int, timeout: float) -> SmokeTestResult:
        with tempfile.TemporaryDirectory(prefix="reescale_smoke_") as tmp:
            source = Path(tmp) / "in.png"
            output = Path(tmp) / "out.png"
            source.write_bytes(smoke_test_png(SMOKE_TEST_SIZE))
            command = (
                executable,
                "-i",
                str(source),
                "-o",
                str(output),
                "-n",
                "realesr-animevideov3",
                "-s",
                str(SMOKE_TEST_SCALE),
                "-g",
                str(gpu_id),
                "-f",
                "png",
            )
            started = time.monotonic()
            result = self._runner.run(command, timeout=timeout)
            seconds = time.monotonic() - started
            devices = parse_ncnn_devices(result.stderr + result.stdout)
            if not result.ok:
                return SmokeTestResult(
                    False, seconds, None, devices, _failure_reason(result.stderr, result.returncode)
                )
            size = png_size(output.read_bytes()) if output.is_file() else None
            return SmokeTestResult(True, seconds, size, devices)


def smoke_test_png(size: int) -> bytes:
    """An RGB PNG with a gradient and hard diagonal lines (pure Python, no imaging lib)."""
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # filter type "None"
        for x in range(size):
            line = 255 if (x + y) % 16 < 2 else 0
            rows += bytes((x * 255 // size, y * 255 // size, line))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _png_chunk(b"IEND", b"")
    )


def png_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from a PNG header, or ``None`` if ``data`` is not a PNG."""
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n") or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return int(width), int(height)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def _failure_reason(stderr: str, returncode: int) -> str:
    """The most telling stderr line (ncnn prints device info before the actual error)."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    keywords = ("error", "failed", "invalid", "not found", "timed out", "vkcreate")
    for line in reversed(lines):
        if any(word in line.lower() for word in keywords):
            return line
    return lines[-1] if lines else f"exit code {returncode}"
