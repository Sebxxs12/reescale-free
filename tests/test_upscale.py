"""Unit tests for safe execution of the Lanczos encode use case."""

from pathlib import Path

import pytest

from fakes import FakeLocator, FakeRunner, ok
from reescale_free import cli
from reescale_free.adapters.ffmpeg import FFmpegCommandBuilder
from reescale_free.app.upscale import UpscaleError, upscale_lanczos
from reescale_free.domain.models import (
    CommandResult,
    JobSettings,
    MediaInfo,
    ScanType,
)

pytestmark = pytest.mark.unit


class _Reader:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def read(self, path: Path) -> MediaInfo:
        self.calls.append(path)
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


def _call(
    input_path: Path,
    output_path: Path,
    runner: FakeRunner,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[str, ...]:
    return upscale_lanczos(
        input_path,
        output_path,
        JobSettings(engine="lanczos"),
        reader=_Reader(),
        scan_detector=_ScanDetector(),
        command_builder=FFmpegCommandBuilder("ffmpeg"),
        runner=runner,
        force=force,
        dry_run=dry_run,
    )


def test_refuses_to_overwrite_the_input(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    source.touch()
    with pytest.raises(UpscaleError, match="different from input"):
        _call(source, source, FakeRunner({}))


def test_existing_output_requires_force(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    output = tmp_path / "output.mkv"
    source.touch()
    output.touch()
    with pytest.raises(UpscaleError, match="use --force"):
        _call(source, output, FakeRunner({}))


def test_force_allows_replacing_a_distinct_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    output = tmp_path / "output.mkv"
    source.touch()
    output.write_text("existing output", encoding="utf-8")
    command = FFmpegCommandBuilder("ffmpeg").build(
        source,
        output,
        _Reader().read(source),
        JobSettings(engine="lanczos"),
        force=True,
    )
    runner = FakeRunner({command: CommandResult(command, 0)})

    _call(source, output, runner, force=True)

    assert runner.calls == [command]
    assert "-y" in command


def test_dry_run_returns_command_without_running_encoder(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    output = tmp_path / "output.mkv"
    runner = FakeRunner({})

    command = _call(source, output, runner, dry_run=True)

    assert command[0] == "ffmpeg"
    assert command[-1] == str(output)
    assert "-n" in command
    assert runner.calls == []


def test_nonzero_ffmpeg_exit_is_reported(tmp_path: Path) -> None:
    source = tmp_path / "source.mkv"
    output = tmp_path / "output.mkv"
    command = FFmpegCommandBuilder("ffmpeg").build(
        source,
        output,
        _Reader().read(source),
        JobSettings(engine="lanczos"),
    )
    runner = FakeRunner({command: CommandResult(command, 1, "", "encoder failed")})

    with pytest.raises(UpscaleError, match="encoder failed"):
        _call(source, output, runner)


def test_upscale_cli_dry_run_prints_encode_command(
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
    locator = FakeLocator({"ffprobe": "/usr/bin/ffprobe", "ffmpeg": "/usr/bin/ffmpeg"})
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
                "lanczos",
                "--target",
                "720",
                "--deinterlace",
                "force",
                "--denoise",
                "--dry-run",
            ]
        )
        == 0
    )

    printed = capsys.readouterr().out
    assert "ffmpeg" in printed
    assert (
        "bwdif=mode=send_field,hqdn3d=1.5:1.5:6:6,"
        "scale=1280:720:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt709,"
        "setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709" in printed
    )
    assert str(output) in printed
    assert len(runner.calls) == 2
    assert not output.exists()
