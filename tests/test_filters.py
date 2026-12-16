"""Unit tests for scan-aware pre-processing filter selection."""

import pytest

from reescale_free.domain.filters import choose_filter_chain, processed_frame_rate
from reescale_free.domain.models import ScanType

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("scan_type", "expected_auto", "expected_force"),
    [
        (ScanType.PROGRESSIVE, (), ("bwdif=mode=send_field",)),
        (ScanType.INTERLACED, ("bwdif=mode=send_field",), ("bwdif=mode=send_field",)),
        (ScanType.TELECINED, ("fieldmatch", "decimate"), ("fieldmatch", "decimate")),
        (ScanType.UNKNOWN, (), ("bwdif=mode=send_field",)),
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
        (
            ScanType.INTERLACED,
            "auto",
            ("bwdif=mode=send_field", "hqdn3d=1.5:1.5:6:6"),
        ),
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


@pytest.mark.parametrize(
    ("fps", "filters", "expected"),
    [
        (23.976, (), "2997/125"),
        (29.97, ("fieldmatch", "decimate"), "2997/125"),
        (25.0, ("bwdif=mode=send_field",), "50"),
    ],
)
def test_processed_frame_rate_accounts_for_temporal_filters(
    fps: float,
    filters: tuple[str, ...],
    expected: str,
) -> None:
    assert str(processed_frame_rate(fps, filters)) == expected


def test_processed_frame_rate_rejects_non_positive_values() -> None:
    with pytest.raises(ValueError, match="frame rate must be positive"):
        processed_frame_rate(0, ())
