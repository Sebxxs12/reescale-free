"""Phase 1: pure parsing and hint logic."""

import pytest

from fakes import ENCODERS_OUT, FILTERS_OUT, FILTERS_OUT_V8
from reescale_free.domain.tooling import (
    Check,
    CheckStatus,
    DoctorReport,
    install_hint,
    parse_listing_names,
    parse_tool_version,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023", "6.1.1-3ubuntu5"),
        ("ffmpeg version n7.0.2 Copyright (c) 2000-2024", "n7.0.2"),
        ("ffmpeg version N-117000-gabcdef1234 Copyright (c) 2000-2024", "N-117000-gabcdef1234"),
        ("ffprobe version 4.4.2-0ubuntu0.22.04.1 Copyright", "4.4.2-0ubuntu0.22.04.1"),
        ("built with gcc\nffmpeg version 5.1 Copyright", "5.1"),
        ("", None),
        ("command not found", None),
        ("some other tool version 1.0", None),
    ],
)
def test_parse_tool_version(text: str, expected: str | None) -> None:
    assert parse_tool_version(text) == expected


def test_parse_encoders_listing() -> None:
    names = parse_listing_names(ENCODERS_OUT)
    assert {"libx264", "libx265", "aac"} <= names
    # Legend lines before the separator must not leak in.
    assert "=" not in names
    assert "Video" not in names


def test_parse_filters_listing() -> None:
    names = parse_listing_names(FILTERS_OUT)
    assert {"abench", "acompressor"} <= names  # audio filters are listed too
    assert {"bwdif", "decimate", "fieldmatch", "hqdn3d", "idet", "scale", "yadif"} <= names
    # The filters listing has no "------" separator; legend lines must still be skipped.
    assert "=" not in names
    assert "Timeline" not in names
    assert len(names) == 9


def test_parse_filters_listing_ffmpeg8_two_char_flags() -> None:
    names = parse_listing_names(FILTERS_OUT_V8)
    assert {"bwdif", "decimate", "fieldmatch", "hqdn3d", "idet", "scale", "yadif"} <= names
    assert {"aap", "abench"} <= names
    assert "=" not in names
    assert len(names) == 9


def test_parse_garbage_listing_is_empty() -> None:
    assert parse_listing_names("garbage\nmore garbage") == frozenset()
    assert parse_listing_names("") == frozenset()


@pytest.mark.parametrize(
    ("platform", "fragment"),
    [("win32", "winget"), ("darwin", "brew"), ("linux", "apt")],
)
def test_ffmpeg_install_hint_per_platform(platform: str, fragment: str) -> None:
    assert fragment in install_hint("ffmpeg", platform)
    assert fragment in install_hint("ffprobe", platform)


def test_realesrgan_hint_mentions_option_and_env() -> None:
    hint = install_hint("realesrgan", "linux")
    assert "--realesrgan-path" in hint
    assert "REESCALE_REALESRGAN" in hint


def test_unknown_tool_has_empty_hint() -> None:
    assert install_hint("nothing", "linux") == ""


def test_report_ok_ignores_warnings_but_not_failures() -> None:
    ok = Check("a", CheckStatus.OK)
    warn = Check("b", CheckStatus.WARN)
    fail = Check("c", CheckStatus.FAIL)
    assert DoctorReport((ok, warn)).ok
    assert not DoctorReport((ok, warn, fail)).ok
    assert DoctorReport((ok, warn, fail)).failures == (fail,)
    assert DoctorReport((ok, warn, fail)).warnings == (warn,)
