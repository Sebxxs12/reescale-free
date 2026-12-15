"""Unit tests for RIFE frame interpolation."""

from pathlib import Path

import pytest

from fakes import FakeRunner
from reescale_free.adapters.rife import RIFEError, RIFEInterpolator
from reescale_free.domain.models import JobSettings

pytestmark = pytest.mark.unit


def test_rife_command_targets_interpolated_frame_count(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "frame_00000000.png").touch()
    (source / "frame_00000001.png").touch()
    settings = JobSettings(
        interpolation="rife",
        interpolation_scale=2,
        rife_model="rife-v4",
        temporal_tta=True,
    )

    command = RIFEInterpolator(FakeRunner({}), "rife").build_command(
        source,
        tmp_path / "output",
        settings,
    )

    assert command[0] == "rife"
    assert command[command.index("-n") + 1] == "4"
    assert command[command.index("-m") + 1] == "rife-v4"
    assert "-z" in command
    assert command[command.index("-f") + 1] == "frame_%08d.png"


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (JobSettings(interpolation="off"), "interpolation must be rife"),
        (
            JobSettings(interpolation="rife", interpolation_scale=5),
            "interpolation scale",
        ),
        (
            JobSettings(interpolation="rife", rife_model="unknown"),
            "RIFE model",
        ),
    ],
)
def test_rife_settings_are_validated(
    tmp_path: Path,
    settings: JobSettings,
    message: str,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "frame_00000000.png").touch()

    with pytest.raises(RIFEError, match=message):
        RIFEInterpolator(FakeRunner({}), "rife").build_command(
            source,
            tmp_path / "output",
            settings,
        )
