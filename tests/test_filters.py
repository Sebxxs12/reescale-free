"""Unit tests for scan-aware pre-processing filter selection."""

import pytest

from reescale_free.domain.filters import choose_filter_chain
from reescale_free.domain.models import ScanType

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("scan_type", "expected_auto", "expected_force"),
    [
        (ScanType.PROGRESSIVE, (), ("bwdif",)),
        (ScanType.INTERLACED, ("bwdif",), ("bwdif",)),
        (ScanType.TELECINED, ("fieldmatch", "decimate"), ("fieldmatch", "decimate")),
        (ScanType.UNKNOWN, (), ("bwdif",)),
    ],
)
def test_auto_and_force_select_filters_for_each_scan_type(
    scan_type: ScanType,
    expected_auto: tuple[str, ...],
    expected_force: tuple[str, ...],
) -> None:
    assert choose_filter_chain(scan_type, deinterlace="auto") == expected_auto
    assert choose_filter_chain(scan_type, deinterlace="force") == expected_force


@pytest.mark.parametrize("scan_type", list(ScanType))
def test_off_disables_deinterlacing_for_every_scan_type(scan_type: ScanType) -> None:
    assert choose_filter_chain(scan_type, deinterlace="off") == ()


@pytest.mark.parametrize(
    ("scan_type", "deinterlace", "expected"),
    [
        (ScanType.PROGRESSIVE, "auto", ("hqdn3d=1.5:1.5:6:6",)),
        (ScanType.INTERLACED, "auto", ("bwdif", "hqdn3d=1.5:1.5:6:6")),
        (
            ScanType.TELECINED,
            "auto",
            ("fieldmatch", "decimate", "hqdn3d=1.5:1.5:6:6"),
        ),
        (ScanType.UNKNOWN, "off", ("hqdn3d=1.5:1.5:6:6",)),
    ],
)
def test_denoise_is_appended_after_deinterlacing(
    scan_type: ScanType,
    deinterlace: str,
    expected: tuple[str, ...],
) -> None:
    assert choose_filter_chain(scan_type, deinterlace=deinterlace, denoise=True) == expected


def test_progressive_auto_has_no_preprocessing_filters() -> None:
    assert choose_filter_chain(ScanType.PROGRESSIVE, deinterlace="auto") == ()


def test_invalid_deinterlace_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="deinterlace must be one of"):
        choose_filter_chain(ScanType.PROGRESSIVE, deinterlace="sometimes")
