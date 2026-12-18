"""Unit tests for the Real-ESRGAN frame pipeline."""

import re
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
            frame_count = 24
            if "-vf" in command:
                vf = command[command.index("-vf") + 1]
                match = re.search(r"trim=start_frame=(\d+):end_frame=(\d+)", vf)
                if match:
                    frame_count = int(match.group(2)) - int(match.group(1))
            for frame_number in range(frame_count):
                (pattern.parent / f"frame_{frame_number:08d}.png").write_bytes(b"input")
        elif "-an" in command or "-f" in command:
            target = Path(command[-1])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"mkv")
        return CommandResult(command, 0)


class _CopyEngine:
    name = "fake"

    def __init__(self, *, output_frames: int = 24, output_offset: int = 0) -> None:
        self.output_frames = output_frames
        self.output_offset = output_offset
        self.directories: tuple[Path, Path] | None = None

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        self.directories = (src, dst)
        return ("fake-upscale", str(src), str(dst))

    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        self.directories = (src, dst)
        source_frames = sorted(src.glob("frame_*.png"))
        for index, path in enumerate(source_frames[: self.output_frames]):
            frame_number = index + self.output_offset
            (dst / f"frame_{frame_number:08d}.png").write_bytes(b"upscaled")


class _FailedEngine(_CopyEngine):
    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        self.directories = (src, dst)
        raise RealESRGANError("binary failed")


class _InterruptedEngine(_CopyEngine):
    def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        self.directories = (src, dst)
        if src.parent.name == "chunk_00001":
            raise RealESRGANError("simulated interruption")
        super().upscale_frames(src, dst, settings)


class _RIFEInterpolator:
    name = "rife"

    def build_command(self, src: Path, dst: Path, settings: JobSettings) -> tuple[str, ...]:
        return ("rife", str(src), str(dst), "-n", str(settings.interpolation_scale))

    def interpolate_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
        source_frames = sorted(src.glob("frame_*.png"))
        for index, path in enumerate(source_frames):
            for offset in range(settings.interpolation_scale):
                frame_number = index * settings.interpolation_scale + offset
                (dst / f"frame_{frame_number:08d}.png").write_bytes(path.read_bytes())


class _StateStore:
    def __init__(self, state: dict[str, object] | None = None) -> None:
        self.state = state
        self.saved: list[dict[str, object]] = []
        self.clear_calls = 0

    def load(self) -> dict[str, object] | None:
        return self.state

    def save(self, state: dict[str, object]) -> None:
        self.saved.append(state)
        self.state = state

    def clear(self) -> None:
        self.clear_calls += 1
        self.state = None


class _DiskChecker:
    def __init__(self, free_bytes: int) -> None:
        self.free_bytes_value = free_bytes

    def free_bytes(self, directory: Path) -> int:
        return self.free_bytes_value


def _call(
    source: Path,
    output: Path,
    runner: _FrameRunner,
    engine: _CopyEngine,
    *,
    resume: bool = False,
    state_store: object | None = None,
    disk_checker: object | None = None,
    chunk_size: int = 1000,
    progress: object | None = None,
    interpolation: str = "off",
    interpolator: object | None = None,
) -> tuple[tuple[str, ...], ...]:
    return upscale_realesrgan(
        source,
        output,
        JobSettings(
            engine="realesrgan",
            chunk_size=chunk_size,
            interpolation=interpolation,
            interpolation_scale=2,
        ),
        reader=_Reader(),
        scan_detector=_ScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        engine=engine,
        runner=runner,
        resume=resume,
        state_store=state_store,  # type: ignore[arg-type]
        disk_checker=disk_checker,  # type: ignore[arg-type]
        progress=progress,  # type: ignore[arg-type]
        interpolator=interpolator,  # type: ignore[arg-type]
    )


def test_frame_pipeline_runs_all_stages_and_cleans_temporary_files(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner()
    engine = _CopyEngine()

    commands = _call(source, tmp_path / "output.mkv", runner, engine)

    assert len(commands) == 1
    assert len(runner.calls) == 2
    assert runner.calls[0][0:1] == ("ffmpeg",)
    assert runner.calls[1] == commands[0]
    assert engine.directories is not None
    assert not engine.directories[0].exists()
    assert not engine.directories[1].exists()


def test_failed_extraction_reports_error_and_keeps_resume_workspace(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner(fail_extraction=True)

    with pytest.raises(UpscaleError, match="extract failed"):
        _call(source, tmp_path / "output.mkv", runner, _CopyEngine())

    assert runner.temporary_directories
    assert runner.temporary_directories[0].exists()


def test_frame_count_mismatch_blocks_encoding_and_keeps_resume_workspace(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner()
    engine = _CopyEngine(output_frames=1)

    with pytest.raises(UpscaleError, match="produced 1 frames; expected 24"):
        _call(source, tmp_path / "output.mkv", runner, engine)

    assert len(runner.calls) == 1
    assert engine.directories is not None
    assert engine.directories[0].exists()
    assert engine.directories[1].exists()


def test_frame_name_mismatch_blocks_encoding_and_keeps_resume_workspace(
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
    assert engine.directories[0].exists()
    assert engine.directories[1].exists()


def test_real_esrgan_failure_keeps_resume_workspace(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    engine = _FailedEngine()

    with pytest.raises(RealESRGANError, match="binary failed"):
        _call(source, tmp_path / "output.mkv", _FrameRunner(), engine)

    assert engine.directories is not None
    assert engine.directories[0].exists()
    assert engine.directories[1].exists()


def test_disk_space_shortfall_blocks_processing(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    runner = _FrameRunner()

    with pytest.raises(UpscaleError, match="not enough disk space"):
        _call(
            source,
            tmp_path / "output.mkv",
            runner,
            _CopyEngine(),
            disk_checker=_DiskChecker(1),
        )

    assert runner.calls == []


def test_resume_refuses_changed_settings(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    state_store = _StateStore({"settings_hash": "changed"})

    with pytest.raises(UpscaleError, match="resume refused"):
        _call(
            source,
            tmp_path / "output.mkv",
            _FrameRunner(),
            _CopyEngine(),
            resume=True,
            state_store=state_store,
        )


def test_chunk_progress_reports_completed_frames(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    updates: list[tuple[int, int]] = []

    _call(
        source,
        tmp_path / "output.mkv",
        _FrameRunner(),
        _CopyEngine(),
        chunk_size=10,
        progress=lambda done, total: updates.append((done, total)),
    )

    assert updates == [(10, 24), (20, 24), (24, 24)]


def test_rife_interpolation_doubles_final_frame_count(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    updates: list[tuple[int, int]] = []

    _call(
        source,
        tmp_path / "output.mkv",
        _FrameRunner(),
        _CopyEngine(),
        chunk_size=24,
        interpolation="rife",
        interpolator=_RIFEInterpolator(),
        progress=lambda done, total: updates.append((done, total)),
    )

    assert updates == [(48, 48)]


def test_resume_skips_completed_chunks(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    output = tmp_path / "output.mkv"
    state_store = _StateStore()

    with pytest.raises(RealESRGANError, match="simulated interruption"):
        _call(
            source,
            output,
            _FrameRunner(),
            _InterruptedEngine(),
            state_store=state_store,
            chunk_size=10,
        )

    assert state_store.state is not None
    assert state_store.state["completed_chunks"] == [0]

    runner = _FrameRunner()
    _call(
        source,
        output,
        runner,
        _CopyEngine(),
        resume=True,
        state_store=state_store,
        chunk_size=10,
    )

    assert state_store.state is None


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


def test_final_chunk_accepts_fewer_frames_when_container_duration_rounds_up(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video")

    class _ShortFinalRunner(_FrameRunner):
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
                # Container duration estimated 24 frames, but the video stream has 23 frames.
                for frame_number in range(23):
                    (pattern.parent / f"frame_{frame_number:08d}.png").write_bytes(b"input")
            return CommandResult(command, 0)

    runner = _ShortFinalRunner()
    engine = _CopyEngine(output_frames=24)
    commands = upscale_realesrgan(
        source,
        tmp_path / "output.mkv",
        JobSettings(target_height=1080, engine="realesrgan", scale=2),
        reader=_Reader(),
        scan_detector=_ScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        engine=engine,
        runner=runner,
    )
    assert len(commands) == 1


def test_24min_1440p_episode_disk_estimate_fits_under_10_gib() -> None:
    from reescale_free.app.upscale import _estimated_storage_bytes

    # 24 minutes at 24 fps = 34,560 frames, 1000 frames per chunk, 2560x1440 (2K).
    needed_gib = _estimated_storage_bytes(1000, 34_560, 2560, 1440) / (1024**3)
    assert needed_gib < 10.0


def test_multi_chunk_pipeline_encodes_segments_and_concats_losslessly(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    output = tmp_path / "output.mkv"
    runner = _FrameRunner()

    commands = _call(source, output, runner, _CopyEngine(), chunk_size=10)

    assert len(commands) == 1
    concat_cmd = commands[0]
    assert "-f" in concat_cmd and "concat" in concat_cmd
    assert "-c" in concat_cmd and concat_cmd[concat_cmd.index("-c") + 1] == "copy"
    # 3 chunks: each extracted + encoded = 6 calls, plus 1 final concat = 7 calls.
    assert len(runner.calls) == 7
    assert not (tmp_path / f".{output.name}.reescale_free").exists()


def test_dedup_upscales_only_unique_frames_and_reports_stages(tmp_path: Path) -> None:
    source = tmp_path / "anime.mkv"
    source.touch()
    output = tmp_path / "out.mkv"
    upscaled_counts: list[int] = []
    stages: list[str] = []

    class _PatternRunner(_FrameRunner):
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
                # 24 frames with only 4 distinct drawings (6x repeated each, like anime on 3s)
                for idx in range(24):
                    (pattern.parent / f"frame_{idx:08d}.png").write_bytes(
                        f"drawing-{idx // 6}".encode()
                    )
            return CommandResult(command, 0)

    class _CountingEngine(_CopyEngine):
        def upscale_frames(self, src: Path, dst: Path, settings: JobSettings) -> None:
            frames = sorted(src.glob("frame_*.png"))
            upscaled_counts.append(len(frames))
            super().upscale_frames(src, dst, settings)

    upscale_realesrgan(
        source,
        output,
        JobSettings(target_height=1080, engine="realesrgan", scale=2, dedup=True),
        reader=_Reader(),
        scan_detector=_ScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        engine=_CountingEngine(),
        runner=_PatternRunner(),
        stage=lambda key, _c, _t, _d: stages.append(key),
    )
    assert upscaled_counts == [4]
    assert stages == ["extract", "upscale", "encode"]
