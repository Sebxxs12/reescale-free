"""Unit tests for ffprobe parsing, idet classification, and the probe use case."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fakes import FakeLocator, FakeRunner, ok
from reescale_free import cli
from reescale_free.adapters.ffprobe import FFprobeAdapter, FFprobeError, parse_ffprobe_json
from reescale_free.adapters.idet import (
    FFmpegIdetAdapter,
    ScanDetectionError,
    parse_idet_scan_type,
)
from reescale_free.app.probe import probe_media
from reescale_free.domain.models import CommandResult, ScanType, StreamKind

FIXTURES = Path(__file__).parent / "fixtures" / "ffprobe"
IDET_PROGRESSIVE = """\
[Parsed_idet_0] Repeated Fields: Neither: 100 Top: 0 Bottom: 0
[Parsed_idet_0] Multi frame detection: TFF: 0 BFF: 0 Progressive: 96 Undetermined: 4
"""
IDET_INTERLACED = """\
[Parsed_idet_0] Repeated Fields: Neither: 100 Top: 0 Bottom: 0
[Parsed_idet_0] Multi frame detection: TFF: 90 BFF: 2 Progressive: 8 Undetermined: 0
"""
IDET_TELECINED = """\
[Parsed_idet_0] Repeated Fields: Neither: 80 Top: 12 Bottom: 8
[Parsed_idet_0] Multi frame detection: TFF: 50 BFF: 10 Progressive: 35 Undetermined: 5
"""

pytestmark = pytest.mark.unit


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _responses(
    path: Path, ffprobe_json: str = _fixture("progressive.json")
) -> dict[tuple[str, ...], CommandResult]:
    ffprobe_args = (
        "/usr/bin/ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        str(path),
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
        str(path),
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
    return {
        ffprobe_args: ok(ffprobe_args, ffprobe_json),
        ffmpeg_args: CommandResult(ffmpeg_args, 0, "", IDET_PROGRESSIVE),
    }


def test_progressive_metadata_and_fractional_frame_rate() -> None:
    info = parse_ffprobe_json(Path("episode.mkv"), _fixture("progressive.json"))
    assert (info.width, info.height) == (1920, 1080)
    assert info.fps == pytest.approx(24000 / 1001)
    assert info.duration_s == pytest.approx(120.12)
    assert info.field_order == "progressive"
    assert info.sar == (1, 1)
    assert info.dar == (16, 9)
    assert info.streams[1].kind is StreamKind.AUDIO
    assert info.streams[1].language == "jpn"


def test_interlaced_metadata_is_parsed() -> None:
    info = parse_ffprobe_json(Path("dvd.mkv"), _fixture("interlaced.json"))
    assert info.field_order == "tt"
    assert info.sar == (8, 9)
    assert info.dar == (4, 3)


def test_multiple_audio_and_subtitle_streams_are_preserved() -> None:
    info = parse_ffprobe_json(Path("multi.mkv"), _fixture("multi_audio.json"))
    assert [stream.kind for stream in info.streams] == [
        StreamKind.VIDEO,
        StreamKind.AUDIO,
        StreamKind.AUDIO,
        StreamKind.SUBTITLE,
    ]
    assert [stream.language for stream in info.streams[1:]] == ["jpn", "eng", "eng"]


def test_video_without_audio_is_supported() -> None:
    info = parse_ffprobe_json(Path("silent.mkv"), _fixture("no_audio.json"))
    assert len(info.streams) == 1
    assert info.streams[0].kind is StreamKind.VIDEO


def test_missing_display_aspect_ratio_is_derived_from_sar() -> None:
    info = parse_ffprobe_json(Path("anamorphic.mkv"), _fixture("odd_sar.json"))
    assert (info.width, info.height) == (720, 480)
    assert info.sar == (8, 9)
    assert info.dar == (4, 3)


def test_missing_average_frame_rate_uses_nominal_rate() -> None:
    data = json.loads(_fixture("progressive.json"))
    data["streams"][0]["avg_frame_rate"] = "0/0"
    info = parse_ffprobe_json(Path("nominal.mkv"), json.dumps(data))
    assert info.fps == pytest.approx(24000 / 1001)


@pytest.mark.parametrize(
    ("output", "field_order", "expected"),
    [
        (IDET_PROGRESSIVE, "unknown", ScanType.PROGRESSIVE),
        (IDET_INTERLACED, "unknown", ScanType.INTERLACED),
        (IDET_TELECINED, "unknown", ScanType.TELECINED),
        (IDET_INTERLACED, "progressive", ScanType.PROGRESSIVE),
        (IDET_PROGRESSIVE, "tt", ScanType.INTERLACED),
    ],
)
def test_idet_scan_type_classification(output: str, field_order: str, expected: ScanType) -> None:
    assert parse_idet_scan_type(output, field_order=field_order) is expected


def test_idet_rejects_output_without_summary() -> None:
    with pytest.raises(ScanDetectionError, match="did not contain"):
        parse_idet_scan_type("no idet summary")


def test_ffprobe_json_must_contain_a_video_stream() -> None:
    with pytest.raises(FFprobeError, match="no video stream"):
        parse_ffprobe_json(Path("audio-only.mkv"), '{"streams": [{"codec_type": "audio"}]}')


def test_ffprobe_invalid_json_has_a_clear_error() -> None:
    with pytest.raises(FFprobeError, match="invalid JSON"):
        parse_ffprobe_json(Path("broken.mkv"), "{")


def test_probe_use_case_calls_both_tools_and_returns_scan_type(tmp_path: Path) -> None:
    path = tmp_path / "input.mkv"
    runner = FakeRunner(_responses(path))

    info = probe_media(
        path,
        FFprobeAdapter(runner, "/usr/bin/ffprobe"),
        FFmpegIdetAdapter(runner, "/usr/bin/ffmpeg"),
    )

    assert info.path == path
    assert info.scan_type is ScanType.PROGRESSIVE
    assert len(runner.calls) == 2
    assert runner.calls[0][0] == "/usr/bin/ffprobe"
    assert runner.calls[1][0] == "/usr/bin/ffmpeg"


def test_probe_reports_ffprobe_execution_error(tmp_path: Path) -> None:
    path = tmp_path / "missing.mkv"
    args = (
        "/usr/bin/ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-print_format",
        "json",
        str(path),
    )
    runner = FakeRunner({args: CommandResult(args, 1, "", "No such file")})
    with pytest.raises(FFprobeError, match="No such file"):
        FFprobeAdapter(runner, "/usr/bin/ffprobe").read(path)


def test_probe_cli_prints_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "episode.mkv"
    runner = FakeRunner(_responses(path))
    locator = FakeLocator({"ffprobe": "/usr/bin/ffprobe", "ffmpeg": "/usr/bin/ffmpeg"})
    monkeypatch.setattr(cli, "SubprocessRunner", lambda: runner)
    monkeypatch.setattr(cli, "PathToolLocator", lambda: locator)

    assert cli.main(["probe", str(path), "--json"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["scan_type"] == "progressive"
    assert output["width"] == 1920
    assert output["streams"][1]["language"] == "jpn"


def test_probe_cli_reports_errors_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "PathToolLocator", lambda: FakeLocator({}))
    assert cli.main(["probe", "missing.mkv"]) == 1
    output = capsys.readouterr()
    assert "ffprobe was not found" in output.err
    assert "Traceback" not in output.err
