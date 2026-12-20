"""Ports: the interfaces the application layer depends on.

Adapters implement these; tests replace them with fakes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

from .domain.lab import CropRegion
from .domain.models import CommandResult, JobSettings, MediaInfo, ScanType
from .domain.tooling import SmokeTestResult


class CommandRunner(Protocol):
    """The only way the program starts external processes."""

    def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        """Run ``args`` (never through a shell) and return its result."""
        ...


class ToolLocator(Protocol):
    """Finds executables on the machine."""

    def which(self, name: str) -> str | None:
        """Return the full path of ``name`` or ``None`` if it is not available."""
        ...


class MediaInfoReader(Protocol):
    """Reads typed media metadata from an input file."""

    def read(self, path: Path) -> MediaInfo: ...


class ScanTypeDetector(Protocol):
    """Infers a video's scan type from a sampled segment."""

    def detect(self, path: Path, *, field_order: str) -> ScanType: ...


class EncodeCommandBuilder(Protocol):
    """Builds no-shell FFmpeg commands for a media job."""

    def build(
        self,
        input_path: Path,
        output_path: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        *,
        force: bool,
        preview_start: float = 0,
        preview_seconds: float | None = None,
    ) -> tuple[str, ...]: ...

    def build_extract_frames(
        self,
        input_path: Path,
        frame_pattern: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        *,
        start_frame: int = 0,
        frame_count: int | None = None,
        preview_start: float = 0,
    ) -> tuple[str, ...]: ...

    def build_from_frames(
        self,
        frame_pattern: Path,
        input_path: Path,
        output_path: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        frame_rate: Fraction,
        *,
        force: bool,
        preview_start: float = 0,
        preview_seconds: float | None = None,
    ) -> tuple[str, ...]: ...

    def build_encode_chunk(
        self,
        frame_pattern: Path,
        segment_path: Path,
        media_info: MediaInfo,
        settings: JobSettings,
        frame_rate: Fraction,
    ) -> tuple[str, ...]: ...

    def build_concat_chunks(
        self,
        concat_list: Path,
        input_path: Path,
        output_path: Path,
        *,
        force: bool,
        preview_start: float = 0,
        preview_seconds: float | None = None,
    ) -> tuple[str, ...]: ...

    def build_extract_thumbnails(
        self,
        frame_pattern: Path,
        raw_output: Path,
    ) -> tuple[str, ...]: ...


class LabImageBuilder(Protocol):
    """Builds FFmpeg commands to crop frames with nearest-neighbour zoom and stack columns."""

    def build_extract_crop(
        self,
        video_path: Path,
        timestamp: float,
        crop: CropRegion,
        out_size: tuple[int, int],
        output_png: Path,
    ) -> tuple[str, ...]: ...

    def build_compose_comparison(
        self,
        columns: Sequence[tuple[Path, Path]],
        output_png: Path,
    ) -> tuple[str, ...]: ...


class UpscaleEngine(Protocol):
    """A way of turning a directory of low-res frames into high-res frames."""

    name: str

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]: ...

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None: ...


class FrameInterpolator(Protocol):
    """Interpolates a directory of frames to a higher temporal frame rate."""

    name: str

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]: ...

    def interpolate_frames(self, src: Path, dst: Path, settings: JobSettings) -> None: ...


class StateStore(Protocol):
    """Persists job progress so an interrupted run can resume."""

    def load(self) -> dict[str, Any] | None: ...

    def save(self, state: dict[str, Any]) -> None: ...

    def clear(self) -> None: ...


class DiskSpaceChecker(Protocol):
    """Reports free filesystem capacity for temporary-frame storage."""

    def free_bytes(self, directory: Path) -> int: ...


class AIEngineDiagnostics(Protocol):
    """Proves that an installed AI upscaler can really run on this machine."""

    def missing_model_files(self, executable: str, files: Sequence[str]) -> tuple[str, ...]:
        """Names from ``files`` that are absent from the ``models/`` folder of ``executable``."""
        ...

    def smoke_test(self, executable: str, *, gpu_id: int, timeout: float) -> SmokeTestResult:
        """Upscale a tiny generated image and report time, output size and GPU devices."""
        ...


class FileDownloader(Protocol):
    """Downloads a remote HTTPS resource to a local file with TLS verification."""

    def download(
        self,
        url: str,
        destination: Path,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> None: ...
