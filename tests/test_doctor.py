"""Phase 1: the doctor use case, driven entirely by fakes."""

import pytest

from fakes import (
    ENCODERS_OUT,
    FILTERS_OUT,
    FILTERS_OUT_V8,
    FakeLocator,
    FakeRunner,
    healthy_environment,
    ok,
)
from reescale_free.app.doctor import format_report, run_doctor
from reescale_free.domain.models import CommandResult
from reescale_free.domain.tooling import CheckStatus, DoctorReport

pytestmark = pytest.mark.unit


def status_of(report: DoctorReport, name: str) -> CheckStatus:
    matches = [c for c in report.checks if c.name == name]
    assert len(matches) == 1, f"expected exactly one check named {name!r}"
    return matches[0].status


def test_everything_installed_passes_without_warnings() -> None:
    runner, locator = healthy_environment()
    report = run_doctor(runner, locator)
    assert report.ok
    assert report.warnings == ()
    assert "6.1.1-3ubuntu5" in next(c for c in report.checks if c.name == "ffmpeg").detail


def test_missing_ffmpeg_fails_with_hint_and_skips_dependent_checks() -> None:
    runner = FakeRunner({})
    locator = FakeLocator({"ffprobe": "/usr/bin/ffprobe"})
    report = run_doctor(runner, locator, platform="darwin")
    assert not report.ok
    ffmpeg = next(c for c in report.checks if c.name == "ffmpeg")
    assert ffmpeg.status is CheckStatus.FAIL
    assert "brew" in ffmpeg.hint
    assert not any(c.name.startswith(("encoder", "filter")) for c in report.checks)


def test_ffmpeg8_filter_listing_format_passes() -> None:
    runner, locator = healthy_environment(filters=FILTERS_OUT_V8)
    report = run_doctor(runner, locator)
    assert report.ok
    assert report.warnings == ()


def test_missing_ffprobe_fails() -> None:
    runner, locator = healthy_environment()
    locator.tools.pop("ffprobe")
    report = run_doctor(runner, locator)
    assert not report.ok
    assert status_of(report, "ffprobe") is CheckStatus.FAIL


def test_missing_required_encoder_fails() -> None:
    no_x265 = ENCODERS_OUT.replace("libx265", "libfoo265")
    runner, locator = healthy_environment(encoders=no_x265)
    report = run_doctor(runner, locator)
    assert not report.ok
    assert status_of(report, "encoder libx265") is CheckStatus.FAIL
    assert status_of(report, "encoder libx264") is CheckStatus.OK


@pytest.mark.parametrize("name", ["bwdif", "fieldmatch", "decimate", "idet", "scale"])
def test_missing_required_filter_fails(name: str) -> None:
    broken = FILTERS_OUT.replace(f" {name} ", " xx ")
    runner, locator = healthy_environment(filters=broken)
    report = run_doctor(runner, locator)
    assert not report.ok
    assert status_of(report, f"filter {name}") is CheckStatus.FAIL


def test_missing_optional_items_only_warn() -> None:
    encoders = ENCODERS_OUT.replace("libx264", "libfoo264")
    filters = FILTERS_OUT.replace(" yadif ", " xx ").replace(" hqdn3d ", " xx ")
    runner, locator = healthy_environment(encoders=encoders, filters=filters)
    report = run_doctor(runner, locator)
    assert report.ok
    assert status_of(report, "encoder libx264") is CheckStatus.WARN
    assert status_of(report, "filter yadif") is CheckStatus.WARN
    assert status_of(report, "filter hqdn3d") is CheckStatus.WARN


def test_missing_realesrgan_is_only_a_warning() -> None:
    runner, locator = healthy_environment(realesrgan=None)
    report = run_doctor(runner, locator, platform="linux")
    assert report.ok
    check = next(c for c in report.checks if c.name == "realesrgan")
    assert check.status is CheckStatus.WARN
    assert "--realesrgan-path" in check.hint


def test_explicit_realesrgan_path_is_looked_up_instead_of_the_default_name() -> None:
    runner, locator = healthy_environment(realesrgan=None)
    locator.tools["/custom/rs"] = "/custom/rs"
    report = run_doctor(runner, locator, realesrgan_path="/custom/rs")
    assert status_of(report, "realesrgan") is CheckStatus.OK


def test_ffmpeg_that_cannot_run_fails() -> None:
    runner, locator = healthy_environment()
    runner.responses[("/usr/bin/ffmpeg", "-version")] = CommandResult(
        ("/usr/bin/ffmpeg", "-version"), 1, "", "error while loading shared libraries: libfoo.so"
    )
    report = run_doctor(runner, locator)
    assert not report.ok
    check = next(c for c in report.checks if c.name == "ffmpeg")
    assert check.status is CheckStatus.FAIL
    assert "libfoo" in check.detail


def test_listing_failure_is_reported_as_one_failure() -> None:
    runner, locator = healthy_environment()
    key = ("/usr/bin/ffmpeg", "-hide_banner", "-encoders")
    runner.responses[key] = CommandResult(key, 1, "", "boom")
    report = run_doctor(runner, locator)
    assert not report.ok
    assert status_of(report, "ffmpeg encoders") is CheckStatus.FAIL


def test_unrecognized_version_output_is_tolerated() -> None:
    runner, locator = healthy_environment()
    runner.responses[("/usr/bin/ffmpeg", "-version")] = ok(["/usr/bin/ffmpeg", "-version"], "hello")
    report = run_doctor(runner, locator)
    assert report.ok
    assert "unknown version" in next(c for c in report.checks if c.name == "ffmpeg").detail


def test_commands_use_argument_lists_and_a_timeout_target() -> None:
    runner, locator = healthy_environment()
    run_doctor(runner, locator)
    assert ("/usr/bin/ffmpeg", "-hide_banner", "-encoders") in runner.calls
    assert ("/usr/bin/ffmpeg", "-hide_banner", "-filters") in runner.calls


def test_format_report_for_success() -> None:
    runner, locator = healthy_environment()
    text = format_report(run_doctor(runner, locator))
    assert text.splitlines()[0].startswith("Check")
    assert "All required checks passed." in text
    assert "Hints:" not in text


def test_format_report_for_failure_lists_hints() -> None:
    text = format_report(run_doctor(FakeRunner({}), FakeLocator({}), platform="win32"))
    assert "FAIL" in text
    assert "Hints:" in text
    assert "winget" in text
    assert "required check(s) failed" in text


def test_format_report_mentions_warning_count_when_ok() -> None:
    runner, locator = healthy_environment(realesrgan=None)
    assert "1 warning(s)" in format_report(run_doctor(runner, locator))


def test_report_output_is_plain_ascii() -> None:
    text = format_report(run_doctor(FakeRunner({}), FakeLocator({})))
    assert text.isascii()
