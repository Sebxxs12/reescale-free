"""Tests for display-aspect-preserving target dimensions."""

import pytest

from reescale_free.domain.aspect import target_dimensions

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("width", "height", "sar", "target_height", "expected"),
    [
        (640, 480, (1, 1), 1080, (1440, 1080)),
        (1920, 1080, (1, 1), 1080, (1920, 1080)),
        (720, 480, (8, 9), 1080, (1440, 1080)),
        (853, 480, (1, 1), 1080, (1920, 1080)),
        (721, 480, (1, 1), 1080, (1622, 1080)),
    ],
)
def test_target_dimensions_preserve_display_aspect_ratio(
    width: int,
    height: int,
    sar: tuple[int, int],
    target_height: int,
    expected: tuple[int, int],
) -> None:
    assert target_dimensions(width, height, sar, target_height) == expected


@pytest.mark.parametrize(
    ("width", "height", "sar", "target_height"),
    [
        (0, 480, (1, 1), 1080),
        (720, -1, (1, 1), 1080),
        (720, 480, (0, 1), 1080),
        (720, 480, (1, 0), 1080),
        (720, 480, (1, 1), 0),
        (720, 480, (1, 1), 1079),
    ],
)
def test_invalid_dimensions_are_rejected(
    width: int,
    height: int,
    sar: tuple[int, int],
    target_height: int,
) -> None:
    with pytest.raises(ValueError):
        target_dimensions(width, height, sar, target_height)
