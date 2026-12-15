"""Unit tests for batch discovery and queue isolation."""

from pathlib import Path

import pytest

from reescale_free.app.batch import batch_upscale, discover_media, format_batch_summary

pytestmark = pytest.mark.unit


def test_discover_media_uses_supported_extensions(tmp_path: Path) -> None:
    (tmp_path / "one.mkv").touch()
    (tmp_path / "two.mp4").touch()
    (tmp_path / "notes.txt").touch()

    found = discover_media(tmp_path)

    assert [path.name for path in found] == ["one.mkv", "two.mp4"]


def test_discover_media_honors_glob_patterns(tmp_path: Path) -> None:
    (tmp_path / "episode01.mkv").touch()
    (tmp_path / "episode01.mp4").touch()
    (tmp_path / "bonus.mov").touch()

    found = discover_media(tmp_path, patterns=("episode*.mkv", "bonus*.mov"))

    assert [path.name for path in found] == ["bonus.mov", "episode01.mkv"]


def test_batch_continues_after_failure_and_logs(tmp_path: Path) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    (source / "good.mkv").touch()
    (source / "bad.mkv").touch()

    processed: list[tuple[Path, Path]] = []

    def processor(input_path: Path, output_path: Path) -> None:
        processed.append((input_path, output_path))
        if input_path.name == "bad.mkv":
            raise RuntimeError("corrupt media")

    succeeded, failed, skipped = batch_upscale(source, output, processor=processor)

    assert succeeded == [source / "good.mkv"]
    assert failed == [(source / "bad.mkv", "corrupt media")]
    assert skipped == []
    assert len(processed) == 2
    log = (output / "batch.log").read_text(encoding="utf-8")
    assert "SUCCEEDED" in log
    assert "FAILED" in log


def test_batch_skips_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "episode.mkv").touch()
    (output / "episode.mkv").touch()
    calls = 0

    def processor(input_path: Path, output_path: Path) -> None:
        nonlocal calls
        calls += 1

    succeeded, failed, skipped = batch_upscale(source, output, processor=processor)

    assert succeeded == []
    assert failed == []
    assert skipped == [source / "episode.mkv"]
    assert calls == 0
    assert "SKIPPED" in (output / "batch.log").read_text(encoding="utf-8")


def test_batch_force_replaces_existing_output(tmp_path: Path) -> None:
    source = tmp_path / "input"
    output = tmp_path / "output"
    source.mkdir()
    output.mkdir()
    (source / "episode.mkv").touch()
    (output / "episode.mkv").touch()
    calls: list[Path] = []

    succeeded, failed, skipped = batch_upscale(
        source,
        output,
        force=True,
        processor=lambda input_path, output_path: calls.append(output_path),
    )

    assert succeeded == [source / "episode.mkv"]
    assert failed == []
    assert skipped == []
    assert calls == [output / "episode.mkv"]


def test_batch_summary_reports_counts_and_failures(tmp_path: Path) -> None:
    text = format_batch_summary(
        [tmp_path / "good.mkv"],
        [(tmp_path / "bad.mkv", "corrupt media")],
        [tmp_path / "skipped.mkv"],
    )

    assert "Succeeded: 1" in text
    assert "Failed: 1" in text
    assert "Skipped: 1" in text
    assert "bad.mkv: corrupt media" in text
