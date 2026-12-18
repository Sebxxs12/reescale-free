"""Q2: doctor proves the AI path (model files, GPU smoke test, device list, search dirs)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from fakes import healthy_environment
from reescale_free.adapters import tools as tools_module
from reescale_free.adapters.realesrgan import (
    RealESRGANDiagnostics,
    png_size,
    smoke_test_png,
)
from reescale_free.adapters.tools import PathToolLocator
from reescale_free.adapters.userdata import engine_candidates, user_data_dir
from reescale_free.app.doctor import format_report, run_doctor
from reescale_free.domain.models import CommandResult
from reescale_free.domain.tooling import (
    REQUIRED_MODEL_FILES,
    CheckStatus,
    DoctorReport,
    GpuDevice,
    SmokeTestResult,
    install_hint,
    parse_ncnn_devices,
    preferred_gpu,
)

RTX = GpuDevice(0, "NVIDIA GeForce RTX 4060 Laptop GPU")
NCNN_STDERR = """[0 NVIDIA GeForce RTX 4060 Laptop GPU]  queueC=2[8]  queueG=0[16]  queueT=1[2]
[0 NVIDIA GeForce RTX 4060 Laptop GPU]  bugsbn1=0  bugbilz=0  bugcopc=0  bugihfa=0
[0 NVIDIA GeForce RTX 4060 Laptop GPU]  fp16-p/s/a=1/1/1  int8-p/s/a=1/1/1
[1 AMD Radeon(TM) Graphics]  queueC=1[2]  queueG=0[1]  queueT=2[1]
[1 AMD Radeon(TM) Graphics]  bugsbn1=0  bugbilz=0  bugcopc=0  bugihfa=0
"""


class FakeDiagnostics:
    def __init__(
        self,
        missing: Sequence[str] = (),
        result: SmokeTestResult | None = None,
    ) -> None:
        self.missing = set(missing)
        self.result = result or SmokeTestResult(True, 0.8, (128, 128), (RTX,))
        self.smoke_calls: list[int] = []

    def missing_model_files(self, executable: str, files: Sequence[str]) -> tuple[str, ...]:
        return tuple(name for name in files if name in self.missing)

    def smoke_test(self, executable: str, *, gpu_id: int, timeout: float) -> SmokeTestResult:
        self.smoke_calls.append(gpu_id)
        return self.result


def check(report: DoctorReport, name: str) -> tuple[CheckStatus, str, str]:
    matches = [c for c in report.checks if c.name == name]
    assert len(matches) == 1, [c.name for c in report.checks]
    return matches[0].status, matches[0].detail, matches[0].hint


@pytest.mark.unit
def test_healthy_ai_install_is_green_and_reports_device_and_time() -> None:
    runner, locator = healthy_environment()
    report = run_doctor(runner, locator, ai_diagnostics=FakeDiagnostics())
    assert report.ok
    assert report.warnings == ()
    status, detail, _ = check(report, "realesrgan gpu test")
    assert status is CheckStatus.OK
    assert "RTX 4060" in detail and "64x64 -> 128x128" in detail and "0.8s" in detail
    assert check(report, "gpu devices")[1] == "0: NVIDIA GeForce RTX 4060 Laptop GPU"


@pytest.mark.unit
def test_missing_model_files_fail_and_skip_the_smoke_test() -> None:
    runner, locator = healthy_environment()
    diagnostics = FakeDiagnostics(missing=["realesr-animevideov3-x3.bin"])
    report = run_doctor(runner, locator, ai_diagnostics=diagnostics, data_dir="/data/rs")
    assert not report.ok
    status, detail, hint = check(report, "realesrgan models")
    assert status is CheckStatus.FAIL
    assert "realesr-animevideov3-x3.bin" in detail
    assert "models/" in hint and "/data/rs" in hint
    assert diagnostics.smoke_calls == []


@pytest.mark.unit
def test_optional_anime_model_missing_only_warns() -> None:
    runner, locator = healthy_environment()
    diagnostics = FakeDiagnostics(missing=["realesrgan-x4plus-anime.bin"])
    report = run_doctor(runner, locator, ai_diagnostics=diagnostics)
    assert report.ok
    assert check(report, "model x4plus-anime")[0] is CheckStatus.WARN


@pytest.mark.unit
def test_failed_smoke_test_fails_with_the_engine_error() -> None:
    runner, locator = healthy_environment()
    result = SmokeTestResult(False, 0.1, None, (), "vkCreateInstance failed -9")
    report = run_doctor(runner, locator, ai_diagnostics=FakeDiagnostics(result=result))
    assert not report.ok
    status, detail, hint = check(report, "realesrgan gpu test")
    assert status is CheckStatus.FAIL
    assert "vkCreateInstance failed" in detail
    assert "driver" in hint


@pytest.mark.unit
def test_wrong_output_size_fails() -> None:
    runner, locator = healthy_environment()
    result = SmokeTestResult(True, 0.1, (64, 64), (RTX,))
    report = run_doctor(runner, locator, ai_diagnostics=FakeDiagnostics(result=result))
    assert check(report, "realesrgan gpu test")[0] is CheckStatus.FAIL
    assert "64x64" in check(report, "realesrgan gpu test")[1]


@pytest.mark.unit
def test_smoke_test_can_be_skipped_and_uses_the_requested_gpu() -> None:
    runner, locator = healthy_environment()
    diagnostics = FakeDiagnostics()
    report = run_doctor(runner, locator, ai_diagnostics=diagnostics, smoke_test=False)
    assert check(report, "realesrgan gpu test")[0] is CheckStatus.WARN
    assert diagnostics.smoke_calls == []
    run_doctor(runner, locator, ai_diagnostics=diagnostics, gpu_id=1)
    assert diagnostics.smoke_calls == [1]


@pytest.mark.unit
def test_integrated_gpu_selected_suggests_the_discrete_one() -> None:
    runner, locator = healthy_environment()
    devices = (GpuDevice(0, "AMD Radeon(TM) Graphics"), GpuDevice(1, RTX.name))
    result = SmokeTestResult(True, 2.0, (128, 128), devices)
    report = run_doctor(runner, locator, ai_diagnostics=FakeDiagnostics(result=result))
    status, detail, hint = check(report, "gpu devices")
    assert status is CheckStatus.WARN
    assert "0: AMD Radeon(TM) Graphics; 1: NVIDIA" in detail
    assert "--gpu 1" in hint


@pytest.mark.unit
def test_missing_binary_hint_names_the_data_dir_and_env_var() -> None:
    runner, locator = healthy_environment(realesrgan=None)
    report = run_doctor(
        runner,
        locator,
        platform="win32",
        ai_diagnostics=FakeDiagnostics(),
        data_dir=r"C:\Users\me\AppData\Local\reescale-free\realesrgan",
    )
    status, _, hint = check(report, "realesrgan")
    assert status is CheckStatus.WARN
    assert r"AppData\Local\reescale-free\realesrgan" in hint
    assert "REESCALE_REALESRGAN" in hint and "windows" in hint
    assert format_report(report).isascii()


@pytest.mark.unit
def test_install_hint_points_at_the_release_page() -> None:
    hint = install_hint("realesrgan", "linux")
    assert "github.com/xinntao/Real-ESRGAN/releases" in hint
    assert "ubuntu" in hint


@pytest.mark.unit
def test_parse_ncnn_devices_lists_each_device_once() -> None:
    assert parse_ncnn_devices(NCNN_STDERR) == (RTX, GpuDevice(1, "AMD Radeon(TM) Graphics"))
    assert parse_ncnn_devices("garbage") == ()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "discrete"),
    [
        ("NVIDIA GeForce RTX 4060 Laptop GPU", True),
        ("AMD Radeon RX 7600", True),
        ("Intel(R) Arc(TM) A770 Graphics", True),
        ("Intel Arc A770", True),
        ("AMD Radeon(TM) Graphics", False),
        ("Intel(R) UHD Graphics 620", False),
        ("llvmpipe (LLVM 15.0.7, 256 bits)", False),
    ],
)
def test_discrete_gpu_heuristic(name: str, discrete: bool) -> None:
    assert GpuDevice(0, name).discrete is discrete


@pytest.mark.unit
def test_preferred_gpu() -> None:
    igpu = GpuDevice(0, "AMD Radeon(TM) Graphics")
    assert preferred_gpu((igpu, GpuDevice(1, RTX.name))) == GpuDevice(1, RTX.name)
    assert preferred_gpu((igpu,)) == igpu
    assert preferred_gpu(()) is None


@pytest.mark.unit
def test_generated_png_round_trips_its_size() -> None:
    data = smoke_test_png(64)
    assert png_size(data) == (64, 64)
    assert png_size(b"not a png at all, definitely not") is None


@pytest.mark.unit
def test_diagnostics_adapter_checks_models_folder(tmp_path: Path) -> None:
    exe = tmp_path / "realesrgan-ncnn-vulkan"
    (tmp_path / "models").mkdir()
    for name in REQUIRED_MODEL_FILES[:2]:
        (tmp_path / "models" / name).write_bytes(b"x")
    missing = RealESRGANDiagnostics(FakeRunnerAny()).missing_model_files(
        str(exe), REQUIRED_MODEL_FILES
    )
    assert missing == REQUIRED_MODEL_FILES[2:]


class FakeRunnerAny:
    """Writes a 128x128 PNG where the engine would, then succeeds."""

    def __init__(self, returncode: int = 0, stderr: str = NCNN_STDERR) -> None:
        self.returncode = returncode
        self.stderr = stderr
        self.calls: list[tuple[str, ...]] = []

    def run(self, args: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        command = tuple(args)
        self.calls.append(command)
        if self.returncode == 0:
            Path(command[command.index("-o") + 1]).write_bytes(smoke_test_png(128))
        return CommandResult(command, self.returncode, "", self.stderr)


@pytest.mark.unit
def test_diagnostics_adapter_smoke_test_command_and_result() -> None:
    runner = FakeRunnerAny()
    result = RealESRGANDiagnostics(runner).smoke_test("/opt/rs/rs", gpu_id=1, timeout=5)
    assert result.ok and result.output_size == (128, 128)
    assert result.devices[0] == RTX
    command = runner.calls[0]
    assert command[0] == "/opt/rs/rs"
    assert command[command.index("-n") + 1] == "realesr-animevideov3"
    assert command[command.index("-s") + 1] == "2"
    assert command[command.index("-g") + 1] == "1"


@pytest.mark.unit
def test_diagnostics_adapter_reports_the_error_line() -> None:
    stderr = NCNN_STDERR + "vkAllocateMemory failed\nsomething else\n"
    runner = FakeRunnerAny(returncode=255, stderr=stderr)
    result = RealESRGANDiagnostics(runner).smoke_test("/opt/rs/rs", gpu_id=0, timeout=5)
    assert not result.ok
    assert result.error == "vkAllocateMemory failed"


@pytest.mark.unit
def test_windows_engine_search_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    data = tmp_path / "reescale-free" / "realesrgan"
    (data / "realesrgan-ncnn-vulkan-20220424-windows").mkdir(parents=True)
    candidates = engine_candidates("realesrgan-ncnn-vulkan", "win32")
    assert user_data_dir("win32") == tmp_path / "reescale-free"
    assert candidates[0] == data / "realesrgan-ncnn-vulkan.exe"
    assert candidates[1] == (
        data / "realesrgan-ncnn-vulkan-20220424-windows" / "realesrgan-ncnn-vulkan.exe"
    )
    assert Path(sys.executable).resolve().parent / "realesrgan-ncnn-vulkan.exe" in candidates
    assert engine_candidates("ffmpeg", "win32") == []


@pytest.mark.unit
def test_locator_finds_engine_in_user_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    folder = tmp_path / "reescale-free" / "realesrgan" / "release"
    folder.mkdir(parents=True)
    name = "realesrgan-ncnn-vulkan"
    binary = folder / (f"{name}.exe" if tools_module._is_windows() else name)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    assert PathToolLocator().which(name) == str(binary)
