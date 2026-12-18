"""`doctor` use case: verify that the external tools are present and capable."""

from __future__ import annotations

from collections.abc import Sequence

from ..domain.tooling import (
    OPTIONAL_ENCODERS,
    OPTIONAL_FILTERS,
    OPTIONAL_MODEL_FILES,
    OPTIONAL_REASONS,
    REQUIRED_ENCODERS,
    REQUIRED_FILTERS,
    REQUIRED_MODEL_FILES,
    SMOKE_TEST_SCALE,
    SMOKE_TEST_SIZE,
    Check,
    CheckStatus,
    DoctorReport,
    install_hint,
    parse_listing_names,
    parse_tool_version,
    preferred_gpu,
)
from ..ports import AIEngineDiagnostics, CommandRunner, ToolLocator

TIMEOUT_S = 30.0
SMOKE_TIMEOUT_S = 120.0
REALESRGAN_BINARY = "realesrgan-ncnn-vulkan"


def run_doctor(
    runner: CommandRunner,
    locator: ToolLocator,
    *,
    realesrgan_path: str | None = None,
    platform: str = "linux",
    ai_diagnostics: AIEngineDiagnostics | None = None,
    gpu_id: int = 0,
    smoke_test: bool = True,
    data_dir: str | None = None,
) -> DoctorReport:
    """Run every environment check and return the report (never raises).

    With ``ai_diagnostics`` the Real-ESRGAN checks go beyond "the binary exists": the
    model files are verified and a tiny image is upscaled on the GPU (``smoke_test``).
    ``data_dir`` is the per-user folder that is searched for the engine; it is shown in
    the install hint.
    """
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
        checks.append(
            Check(
                "realesrgan",
                CheckStatus.WARN,
                "not found (optional)",
                install_hint("realesrgan", platform, data_dir),
            )
        )
    elif ai_diagnostics is None:
        checks.append(
            Check(
                "realesrgan",
                CheckStatus.OK,
                f"{realesrgan} (model files are verified when the AI engine runs)",
            )
        )
    else:
        checks.append(Check("realesrgan", CheckStatus.OK, realesrgan))
        checks += _ai_checks(
            ai_diagnostics,
            realesrgan,
            gpu_id=gpu_id,
            smoke_test=smoke_test,
            hint=install_hint("realesrgan", platform, data_dir),
        )

    return DoctorReport(tuple(checks))


def _ai_checks(
    diagnostics: AIEngineDiagnostics,
    executable: str,
    *,
    gpu_id: int,
    smoke_test: bool,
    hint: str,
) -> list[Check]:
    """Model files and a real GPU upscale. A found-but-broken engine is a failure, because
    ``--engine auto`` would pick it and the job would then fail."""
    checks: list[Check] = []
    missing = diagnostics.missing_model_files(executable, REQUIRED_MODEL_FILES)
    if missing:
        checks.append(
            Check(
                "realesrgan models",
                CheckStatus.FAIL,
                f"missing in models/: {', '.join(missing)}",
                "The models/ folder from the release zip must sit next to the executable. " + hint,
            )
        )
        return checks
    checks.append(Check("realesrgan models", CheckStatus.OK, "realesr-animevideov3 x2/x3/x4"))

    optional_missing = diagnostics.missing_model_files(executable, OPTIONAL_MODEL_FILES)
    if optional_missing:
        checks.append(
            Check(
                "model x4plus-anime",
                CheckStatus.WARN,
                "missing (optional)",
                "Only needed for --model realesrgan-x4plus-anime.",
            )
        )
    else:
        checks.append(Check("model x4plus-anime", CheckStatus.OK))

    if not smoke_test:
        checks.append(Check("realesrgan gpu test", CheckStatus.WARN, "skipped (--no-gpu-test)"))
        return checks

    result = diagnostics.smoke_test(executable, gpu_id=gpu_id, timeout=SMOKE_TIMEOUT_S)
    expected = (SMOKE_TEST_SIZE * SMOKE_TEST_SCALE, SMOKE_TEST_SIZE * SMOKE_TEST_SCALE)
    device = next((d for d in result.devices if d.index == gpu_id), None)
    device_label = f"GPU {gpu_id}: {device.name}" if device else f"GPU {gpu_id}"
    size = SMOKE_TEST_SIZE
    if result.ok and result.output_size == expected:
        checks.append(
            Check(
                "realesrgan gpu test",
                CheckStatus.OK,
                f"{device_label}, {size}x{size} -> {expected[0]}x{expected[1]} "
                f"in {result.seconds:.1f}s",
            )
        )
    else:
        if result.ok:
            got = result.output_size
            reason = f"unexpected output size {got[0]}x{got[1]}" if got else "no output image"
        else:
            reason = result.error or "the engine failed"
        checks.append(
            Check(
                "realesrgan gpu test",
                CheckStatus.FAIL,
                f"{device_label}: {reason}",
                "Update the GPU driver (Vulkan runtime), try another --gpu id, or use "
                "--engine lanczos until it works.",
            )
        )

    if result.devices:
        listing = "; ".join(f"{d.index}: {d.name}" for d in result.devices)
        best = preferred_gpu(result.devices)
        if best is not None and best.index != gpu_id and best.discrete:
            checks.append(
                Check(
                    "gpu devices",
                    CheckStatus.WARN,
                    listing,
                    f"GPU {best.index} ({best.name}) looks like the discrete GPU; "
                    f"pass --gpu {best.index} for faster upscaling.",
                )
            )
        else:
            checks.append(Check("gpu devices", CheckStatus.OK, listing))
    return checks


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
