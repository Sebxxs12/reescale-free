"""Unit tests for Real-ESRGAN command construction and execution."""

from pathlib import Path

import pytest

from fakes import FakeRunner
from reescale_free.adapters.realesrgan import RealESRGANEngine, RealESRGANError
from reescale_free.domain.models import CommandResult, JobSettings

pytestmark = pytest.mark.unit


def test_builds_real_esrgan_command_as_arguments() -> None:
    command = RealESRGANEngine(FakeRunner({}), "realesrgan").build_command(
        Path("input frames"),
        Path("upscaled frames"),
        JobSettings(
            model="realesr-animevideov3",
            scale=3,
            gpu_id=1,
            tile_size=256,
            frame_format="jpg",
        ),
    )

    assert command == (
        "realesrgan",
        "-i",
        "input frames",
        "-o",
        "upscaled frames",
        "-n",
        "realesr-animevideov3",
        "-s",
        "3",
        "-f",
        "jpg",
        "-g",
        "1",
        "-t",
        "256",
    )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (JobSettings(model="unknown"), "model"),
        (JobSettings(scale=5), "scale"),
        (JobSettings(gpu_id=-1), "GPU id"),
        (JobSettings(tile_size=-1), "tile size"),
        (JobSettings(frame_format="bmp"), "frame format"),
    ],
)
def test_rejects_unsupported_real_esrgan_settings(
    settings: JobSettings,
    message: str,
) -> None:
    engine = RealESRGANEngine(FakeRunner({}), "realesrgan")

    with pytest.raises(RealESRGANError, match=message):
        engine.build_command(Path("input"), Path("output"), settings)


def test_nonzero_process_exit_is_reported() -> None:
    command = (
        "realesrgan",
        "-i",
        "input",
        "-o",
        "output",
        "-n",
        "realesr-animevideov3",
        "-s",
        "2",
        "-f",
        "png",
        "-g",
        "0",
        "-t",
        "0",
    )
    runner = FakeRunner({command: CommandResult(command, 1, "", "model files missing")})

    with pytest.raises(RealESRGANError, match="model files missing"):
        RealESRGANEngine(runner, "realesrgan").upscale_frames(
            Path("input"),
            Path("output"),
            JobSettings(),
        )
