"""Unit tests for comparison and preview-quality commands."""

from pathlib import Path

import pytest

from reescale_free.app.quality import (
    QualityError,
    build_compare_command,
    build_metric_command,
)

pytestmark = pytest.mark.unit


def test_compare_command_builds_side_by_side_video(tmp_path: Path) -> None:
    command = build_compare_command(
        "ffmpeg",
        tmp_path / "a.mkv",
        tmp_path / "b.mkv",
        tmp_path / "compare.mkv",
        timestamp=10,
        duration=5,
    )

    assert command[0] == "ffmpeg"
    assert "hstack=inputs=2" in command[command.index("-filter_complex") + 1]
    assert command[command.index("-t") + 1] == "5"
    assert command[-1] == str(tmp_path / "compare.mkv")


@pytest.mark.parametrize("metric", ["psnr", "ssim"])
def test_metric_command_is_selectable(metric: str) -> None:
    command = build_metric_command(
        "ffmpeg",
        Path("a.mkv"),
        Path("b.mkv"),
        metric,
    )

    assert f"[0:v][1:v]{metric}" in command


def test_invalid_metric_is_rejected() -> None:
    with pytest.raises(QualityError, match="metric"):
        build_metric_command("ffmpeg", Path("a"), Path("b"), "vmaf")


@pytest.mark.parametrize(
    ("timestamp", "duration"),
    [(-1, 5), (0, 0)],
)
def test_invalid_compare_range_is_rejected(timestamp: float, duration: float) -> None:
    with pytest.raises(QualityError):
        build_compare_command(
            "ffmpeg",
            Path("a"),
            Path("b"),
            Path("compare"),
            timestamp=timestamp,
            duration=duration,
        )
