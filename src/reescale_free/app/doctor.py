"""`doctor` use case: verify that the external tools are present and capable."""

from __future__ import annotations

from collections.abc import Sequence

from ..domain.tooling import (
    OPTIONAL_ENCODERS,
    OPTIONAL_FILTERS,
    OPTIONAL_REASONS,
    REQUIRED_ENCODERS,
    REQUIRED_FILTERS,
    Check,
    CheckStatus,
    DoctorReport,
    install_hint,
    parse_listing_names,
    parse_tool_version,
)
from ..ports import CommandRunner, ToolLocator

TIMEOUT_S = 30.0
REALESRGAN_BINARY = "realesrgan-ncnn-vulkan"


def run_doctor(
    runner: CommandRunner,
    locator: ToolLocator,
    *,
    realesrgan_path: str | None = None,
    platform: str = "linux",
) -> DoctorReport:
    """Run every environment check and return the report (never raises)."""
    checks: list[Check] = []

    ffmpeg = locator.which("ffmpeg")
    if ffmpeg is None:
        checks.append(_missing("ffmpeg", "ffmpeg", platform, CheckStatus.FAIL))
    else:
        checks.append(_version_check(runner, "ffmpeg", ffmpeg))
        checks += _listing_checks(
            runner, ffmpeg, "-encoders", "encoder", REQUIRED_ENCODERS, OPTIONAL_ENCODERS, platform
        )
        checks += _listing_checks(
            runner, ffmpeg, "-filters", "filter", REQUIRED_FILTERS, OPTIONAL_FILTERS, platform
        )

    ffprobe = locator.which("ffprobe")
    if ffprobe is None:
        checks.append(_missing("ffprobe", "ffprobe", platform, CheckStatus.FAIL))
    else:
        checks.append(_version_check(runner, "ffprobe", ffprobe))

    realesrgan = locator.which(realesrgan_path or REALESRGAN_BINARY)
    if realesrgan is None:
        checks.append(_missing("realesrgan", "realesrgan", platform, CheckStatus.WARN))
    else:
        checks.append(
            Check(
                "realesrgan",
                CheckStatus.OK,
                f"{realesrgan} (model files are verified when the AI engine runs)",
            )
        )

    return DoctorReport(tuple(checks))


def format_report(report: DoctorReport) -> str:
    """Plain-ASCII table plus hints, suitable for any terminal."""
    lines = [f"{'Check':<20} {'Status':<6} Detail"]
    for check in report.checks:
        lines.append(f"{check.name:<20} {check.status.value:<6} {check.detail}".rstrip())

    hints = [c for c in report.checks if c.status is not CheckStatus.OK and c.hint]
    if hints:
        lines += ["", "Hints:"]
        lines += [f"- {c.name}: {c.hint}" for c in hints]

    lines.append("")
    if report.ok:
        extra = f" ({len(report.warnings)} warning(s))" if report.warnings else ""
        lines.append(f"All required checks passed{extra}.")
    else:
        lines.append(f"{len(report.failures)} required check(s) failed.")
    return "\n".join(lines)


def _missing(name: str, tool: str, platform: str, status: CheckStatus) -> Check:
    detail = "not found" if status is CheckStatus.FAIL else "not found (optional)"
    return Check(name, status, detail, install_hint(tool, platform))


def _version_check(runner: CommandRunner, name: str, path: str) -> Check:
    result = runner.run([path, "-version"], timeout=TIMEOUT_S)
    if not result.ok:
        reason = _first_line(result.stderr) or f"exit code {result.returncode}"
        return Check(name, CheckStatus.FAIL, f"{path} could not run: {reason}")
    version = parse_tool_version(result.stdout) or "unknown version"
    return Check(name, CheckStatus.OK, f"{version} ({path})")


def _listing_checks(
    runner: CommandRunner,
    ffmpeg: str,
    flag: str,
    label: str,
    required: Sequence[str],
    optional: Sequence[str],
    platform: str,
) -> list[Check]:
    result = runner.run([ffmpeg, "-hide_banner", flag], timeout=TIMEOUT_S)
    if not result.ok:
        return [Check(f"ffmpeg {label}s", CheckStatus.FAIL, f"could not list with {flag}")]

    available = parse_listing_names(result.stdout)
    checks: list[Check] = []
    for name in required:
        if name in available:
            checks.append(Check(f"{label} {name}", CheckStatus.OK))
        else:
            hint = f"This FFmpeg build has no '{name}' {label}; install a full FFmpeg build."
            checks.append(Check(f"{label} {name}", CheckStatus.FAIL, "missing", hint))
    for name in optional:
        if name in available:
            checks.append(Check(f"{label} {name}", CheckStatus.OK))
        else:
            reason = OPTIONAL_REASONS.get(name, "optional")
            checks.append(
                Check(f"{label} {name}", CheckStatus.WARN, "missing (optional)", f"{reason}.")
            )
    return checks


def _first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0] if stripped else ""
