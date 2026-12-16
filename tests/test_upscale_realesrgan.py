"""Unit tests for the Real-ESRGAN frame pipeline."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from fakes import FakeLocator, FakeRunner, ok
from reescale_free import cli
from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.adapters.realesrgan import RealESRGANError
from reescale_free.app.upscale import UpscaleError, upscale_realesrgan
from reescale_free.domain.models import CommandResult, JobSettings, MediaInfo, ScanType

pytestmark = pytest.mark.unit


class _Reader:
    def read(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path,
            width=640,
            height=480,
            fps=24.0,
            duration_s=1.0,
            codec="ffv1",
            pix_fmt="yuv420p",
        )


class _ScanDetector:
    def detect(self, path: Path, *, field_order: str) -> ScanType:
        return ScanType.PROGRESSIVE


class _FrameRunner:
    def __init__(self, *, fail_extraction: bool = False) -> None:
        self.fail_extraction = fail_extraction
        self.calls: list[tuple[str, ...]] = []
        self.temporary_directories: list[Path] = []

    def run(
        self,
        args: Sequence[str],
        *,
        timeout: float | None = None,
    ) -> CommandResult:
        command = tuple(args)
        self.calls.append(command)
        if "-fps_mode" in command:
            pattern = Path(command[-1])
            self.temporary_directories.append(pattern.parent)
            if self.fail_extraction:
                return CommandResult(command, 1, "", "extract failed")
            for frame_number in range(2):
                (pattern.parent / f"frame_{frame_number:08d}.png").write_bytes(b"input")
        return CommandResult(command, 0)


class _CopyEngine:
    name = "fake"

    def __init__(self, *, output_frames: int = 2, output_offset: int = 0) -> None:
        self.output_frames = output_frames
        self.output_offset = output_offset
        self.directories: tuple[Path, Path] | None = None

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        self.directories = (src, dst)
        self.directories = (src, dst)
        return ("fake-upscale", str(src), str(dst))

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        source_frames = sorted(src.glob("frame_*.png"))
        for index, path in enumerate(source_frames[: self.output_frames]):
            frame_number = index + self.output_offset
            (dst / f"frame_{frame_number:08d}.png").write_bytes(b"upscaled")


class _FailedEngine(_CopyEngine):
    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        raise RealESRGANError("binary failed")


def _call(
    source: Path,
    output: Path,
    runner: _FrameRunner,
    engine: _CopyEngine,
) -> tuple[tuple[str, ...], ...]:
    return upscale_realesrgan(
        source,
        output,
        JobSettings(engine="realesrgan"),
        reader=_Reader(),
        scan_detector=_ScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        engine=engine,
        runner=runner,
    )


def test_frame_pipeline_runs_all_stages_and_cleans_temporary_files(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner()
    engine = _CopyEngine()

    commands = _call(source, tmp_path / "output.mkv", runner, engine)

    assert len(commands) == 3
    assert len(runner.calls) == 2
    assert runner.calls[0] == commands[0]
    assert runner.calls[1] == commands[2]
    assert engine.directories is not None
    assert not engine.directories[0].exists()
    assert not engine.directories[1].exists()


def test_failed_extraction_reports_error_and_cleans_temporary_files(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner(fail_extraction=True)

    with pytest.raises(UpscaleError, match="extract failed"):
        _call(source, tmp_path / "output.mkv", runner, _CopyEngine())

    assert runner.temporary_directories
    assert not runner.temporary_directories[0].exists()


def test_frame_count_mismatch_blocks_encoding_and_cleans_temporary_files(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner()
    engine = _CopyEngine(output_frames=1)

    with pytest.raises(UpscaleError, match="produced 1 frames; expected 2"):
        _call(source, tmp_path / "output.mkv", runner, engine)

    assert len(runner.calls) == 1
    assert engine.directories is not None
    assert not engine.directories[0].exists()
    assert not engine.directories[1].exists()


def test_frame_name_mismatch_blocks_encoding_and_cleans_temporary_files(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner()
    engine = _CopyEngine(output_offset=10)

    with pytest.raises(UpscaleError, match="frame names do not match"):
        _call(source, tmp_path / "output.mkv", runner, engine)

    assert len(runner.calls) == 1
    assert engine.directories is not None
    assert not engine.directories[0].exists()
    assert not engine.directories[1].exists()


def test_real_esrgan_failure_cleans_temporary_files(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    engine = _FailedEngine()

    with pytest.raises(RealESRGANError, match="binary failed"):
        _call(source, tmp_path / "output.mkv", _FrameRunner(), engine)

    assert engine.directories is not None
    assert not engine.directories[0].exists()
    assert not engine.directories[1].exists()


def test_realesrgan_cli_dry_run_prints_three_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "source.mkv"
    output = tmp_path / "output.mkv"
    ffprobe_args = (
        "/usr/bin/ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        str(source),
    )
    ffmpeg_args = (
        "/usr/bin/ffmpeg",
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-ss",
        "0",
        "-i",
        str(source),
        "-t",
        "10",
        "-vf",
        "idet",
        "-frames:v",
        "300",
        "-an",
        "-f",
        "null",
        "-",
    )
    probe_json = (Path(__file__).parent / "fixtures" / "ffprobe" / "progressive.json").read_text(
        encoding="utf-8"
    )
    idet_output = (
        "Repeated Fields: Neither: 100 Top: 0 Bottom: 0\n"
        "Multi frame detection: TFF: 0 BFF: 0 Progressive: 96 Undetermined: 4\n"
    )
    runner = FakeRunner(
        {
            ffprobe_args: ok(ffprobe_args, probe_json),
            ffmpeg_args: CommandResult(ffmpeg_args, 0, "", idet_output),
        }
    )
    locator = FakeLocator(
        {
            "ffprobe": "/usr/bin/ffprobe",
            "ffmpeg": "/usr/bin/ffmpeg",
            "realesrgan-ncnn-vulkan": "/usr/bin/realesrgan-ncnn-vulkan",
        }
    )
    monkeypatch.setattr(cli, "SubprocessRunner", lambda: runner)
    monkeypatch.setattr(cli, "PathToolLocator", lambda: locator)

    assert (
        cli.main(
            [
                "upscale",
                str(source),
                "-o",
                str(output),
                "--engine",
                "realesrgan",
                "--dry-run",
            ]
        )
        == 0
    )

    printed = capsys.readouterr().out
    assert "realesrgan-ncnn-vulkan" in printed
    assert "frame_%08d.png" in printed
    assert str(output) in printed
    assert len(printed.splitlines()) == 3
    assert len(runner.calls) == 2
