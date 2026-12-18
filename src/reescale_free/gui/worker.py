"""Background QObject worker for running upscale jobs off the UI thread."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

try:
    from PySide6.QtCore import QObject, Signal
except ImportError as exc:  # pragma: no cover - optional GUI dependency
    raise ImportError(
        'PySide6 is required for the desktop GUI; install it with `pip install -e ".[gui]"`'
    ) from exc

from ..adapters.disk import DiskSpaceChecker as DiskSpaceCheckerAdapter
from ..adapters.downloader import UrllibFileDownloader
from ..adapters.ffmpeg import FFmpegCommandBuilder, detect_ffmpeg_filters
from ..adapters.ffprobe import FFprobeAdapter
from ..adapters.idet import FFmpegIdetAdapter
from ..adapters.realesrgan import RealESRGANDiagnostics, RealESRGANEngine
from ..adapters.rife import RIFEInterpolator
from ..adapters.runner import SubprocessRunner
from ..adapters.state_json import JSONStateStore
from ..adapters.tools import PathToolLocator
from ..adapters.userdata import engine_dir
from ..app.doctor import format_report, run_doctor
from ..app.engine import resolve_engine
from ..app.installer import install_realesrgan
from ..app.upscale import upscale_lanczos, upscale_realesrgan
from ..config.engines import realesrgan_release_for
from ..domain.aspect import auto_model_scale, target_dimensions
from ..domain.filters import choose_filter_chain, deband_filter, resolve_denoise_level
from ..domain.models import SCALE_AUTO, JobSettings
from ..domain.tooling import REQUIRED_MODEL_FILES

REALESRGAN_ENV = "REESCALE_REALESRGAN"
RIFE_ENV = "REESCALE_RIFE"
REALESRGAN_BINARY = "realesrgan-ncnn-vulkan"
RIFE_BINARY = "rife-ncnn-vulkan"


class UpscaleWorker(QObject):
    started = Signal(str)
    stage = Signal(str, str)  # (stage_key: extract|upscale|encode|concat, detail)
    progress = Signal(int, str)
    preview = Signal(str)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        source: Path,
        output: Path,
        settings: JobSettings,
        *,
        realesrgan_path: str | None,
        rife_path: str | None,
    ) -> None:
        super().__init__()
        self.source = source
        self.output = output
        self.settings = settings
        self.realesrgan_path = realesrgan_path
        self.rife_path = rife_path

    def run(self) -> None:
        try:
            self.started.emit(f"Processing {self.source.name}")
            runner = SubprocessRunner()
            locator = PathToolLocator()
            ffprobe = locator.which("ffprobe")
            ffmpeg = locator.which("ffmpeg")
            if ffprobe is None or ffmpeg is None:
                raise RuntimeError("FFmpeg and ffprobe must be available on PATH")

            reader = FFprobeAdapter(runner, ffprobe)
            detector = FFmpegIdetAdapter(runner, ffmpeg)
            available_filters = (
                detect_ffmpeg_filters(runner, ffmpeg)
                if self.settings.denoise in {"strong", "auto"} or self.settings.deband
                else None
            )
            builder = FFmpegCommandBuilder(ffmpeg, available_filters=available_filters)

            choice = resolve_engine(
                self.settings.engine,
                locator,
                binary_name=REALESRGAN_BINARY,
                env_var=REALESRGAN_ENV,
                explicit_path=self.realesrgan_path,
                env_path=os.environ.get(REALESRGAN_ENV),
            )
            self.started.emit(choice.message)
            self.settings = replace(self.settings, engine=choice.engine)

            if choice.engine == "lanczos":
                self.progress.emit(10, "Probing and encoding with Lanczos")
                upscale_lanczos(
                    self.source,
                    self.output,
                    self.settings,
                    reader=reader,
                    scan_detector=detector,
                    command_builder=builder,
                    runner=runner,
                    force=True,
                )
                self.progress.emit(100, "Lanczos encode complete")
            else:
                realesrgan = choice.realesrgan_path
                if realesrgan is None:
                    raise RuntimeError(
                        f"{REALESRGAN_BINARY} was not found; "
                        f"set {REALESRGAN_ENV} or choose it in the GUI"
                    )

                interpolator = None
                if self.settings.interpolation == "rife":
                    rife = self.rife_path or os.environ.get(RIFE_ENV) or locator.which(RIFE_BINARY)
                    if rife is None:
                        raise RuntimeError(
                            f"{RIFE_BINARY} was not found; set {RIFE_ENV} or choose it"
                        )
                    interpolator = RIFEInterpolator(runner, rife)

                started_at = time.monotonic()
                workspace = self.output.parent / f".{self.output.name}.reescale_free"
                probe_info = reader.read(self.source)
                est_total = max(1, math.ceil(probe_info.duration_s * probe_info.fps))
                interp_mult = (
                    self.settings.interpolation_scale
                    if self.settings.interpolation == "rife"
                    else 1
                )
                est_total *= interp_mult
                live_state: dict[str, int] = {"chunk_idx": 0, "done_before": 0}
                stop_monitor = threading.Event()

                def _fmt_eta(seconds: float) -> str:
                    secs = max(0, int(seconds))
                    mins, rem = divmod(secs, 60)
                    hours, mins = divmod(mins, 60)
                    if hours > 0:
                        return f"{hours}h {mins:02d}m"
                    return f"{mins}m {rem:02d}s" if mins > 0 else f"{rem}s"

                def _monitor_live_frames() -> None:
                    ext = self.settings.frame_format
                    last_seen = -1
                    last_preview_at = 0.0
                    while not stop_monitor.wait(0.5):
                        idx = live_state["chunk_idx"]
                        chunk_dir = workspace / f"chunk_{idx:05d}"
                        out_dir = chunk_dir / ("unique_out" if self.settings.dedup else "output")
                        if not out_dir.is_dir():
                            continue
                        files = sorted(out_dir.glob(f"frame_*.{ext}"))
                        count = len(files)
                        if count <= 0:
                            continue
                        global_done = min(
                            est_total,
                            live_state["done_before"] + count * interp_mult,
                        )
                        if global_done == last_seen:
                            continue
                        last_seen = global_done
                        elapsed = max(time.monotonic() - started_at, 0.1)
                        fps = global_done / elapsed
                        eta = (est_total - global_done) / fps if fps > 0 else 0.0
                        pct = max(1, min(99, round(global_done * 100 / est_total)))
                        self.progress.emit(
                            pct,
                            f"AI · {global_done}/{est_total} frames · "
                            f"{fps:.1f} fps · ETA {_fmt_eta(eta)}",
                        )
                        now = time.monotonic()
                        if files and now - last_preview_at >= 2.0:
                            last_preview_at = now
                            self.preview.emit(str(files[-1]))

                def report_stage(key: str, chunk_num: int, total_chunks: int, detail: str) -> None:
                    live_state["chunk_idx"] = max(0, chunk_num - 1)
                    self.stage.emit(key, detail)

                def report_progress(done: int, total: int) -> None:
                    live_state["done_before"] = done
                    percent = max(1, min(99, round(done * 100 / total)))
                    elapsed = max(time.monotonic() - started_at, 0.001)
                    fps = done / elapsed
                    eta_s = max(total - done, 0) / fps if fps > 0 else 0.0
                    self.progress.emit(
                        percent,
                        f"Chunk done · {done}/{total} frames · "
                        f"{fps:.1f} fps · ETA {_fmt_eta(eta_s)}",
                    )
                    frame = workspace / f"latest_preview.{self.settings.frame_format}"
                    if frame.exists():
                        self.preview.emit(str(frame))

                monitor = threading.Thread(target=_monitor_live_frames, daemon=True)
                monitor.start()
                try:
                    upscale_realesrgan(
                        self.source,
                        self.output,
                        self.settings,
                        reader=reader,
                        scan_detector=detector,
                        command_builder=builder,
                        engine=RealESRGANEngine(runner, realesrgan),
                        runner=runner,
                        force=True,
                        resume=False,
                        state_store=JSONStateStore(self.output.parent / ".reescale_state.json"),
                        disk_checker=DiskSpaceCheckerAdapter(),
                        progress=report_progress,
                        stage=report_stage,
                        interpolator=interpolator,
                        log=self.started.emit,
                    )
                finally:
                    stop_monitor.set()
                    monitor.join(timeout=1.5)
                self.progress.emit(100, "AI upscale complete")

            self.succeeded.emit(str(self.output))
        except Exception as exc:  # noqa: BLE001 - report all worker failures in the UI
            self.failed.emit(str(exc))


def detect_engine_status(*, run_smoke: bool = False) -> tuple[bool, str, str]:
    """Check whether Real-ESRGAN and its models are ready.

    Returns ``(ai_ready, badge_text, full_doctor_report)``.
    """
    runner = SubprocessRunner()
    locator = PathToolLocator()
    realesrgan_spec = os.environ.get(REALESRGAN_ENV) or REALESRGAN_BINARY
    realesrgan = locator.which(realesrgan_spec)
    diagnostics = RealESRGANDiagnostics(runner)
    if realesrgan is None:
        report = format_report(
            run_doctor(
                runner,
                locator,
                realesrgan_path=os.environ.get(REALESRGAN_ENV),
                platform="win32" if os.name == "nt" else "linux",
                ai_diagnostics=diagnostics,
                smoke_test=False,
                data_dir=str(engine_dir(REALESRGAN_BINARY)),
            )
        )
        return (False, "Using basic resize: AI engine not found", report)

    missing = diagnostics.missing_model_files(realesrgan, REQUIRED_MODEL_FILES)
    if missing:
        report = format_report(
            run_doctor(
                runner,
                locator,
                realesrgan_path=realesrgan,
                platform="win32" if os.name == "nt" else "linux",
                ai_diagnostics=diagnostics,
                smoke_test=False,
                data_dir=str(engine_dir(REALESRGAN_BINARY)),
            )
        )
        return (False, "AI models missing next to binary", report)

    if run_smoke:
        report_obj = run_doctor(
            runner,
            locator,
            realesrgan_path=realesrgan,
            platform="win32" if os.name == "nt" else "linux",
            ai_diagnostics=diagnostics,
            smoke_test=True,
            data_dir=str(engine_dir(REALESRGAN_BINARY)),
        )
        gpu_check = next((c for c in report_obj.checks if c.name == "realesrgan gpu test"), None)
        if gpu_check is not None and gpu_check.status.value == "OK":
            gpu_label = gpu_check.detail.split(",", 1)[0]
            return (True, f"AI ready · {gpu_label}", format_report(report_obj))
        return (False, "AI GPU check failed", format_report(report_obj))

    return (True, "AI ready · Real-ESRGAN", "")


class PreviewFrameWorker(QObject):
    """Upscale a single frame at ``timestamp_s`` for fast before/after inspection."""

    ready = Signal(str, str, str)  # (before_png, after_png, summary)
    failed = Signal(str)

    def __init__(
        self,
        source: Path,
        timestamp_s: float,
        settings: JobSettings,
    ) -> None:
        super().__init__()
        self.source = source
        self.timestamp_s = max(0.0, timestamp_s)
        self.settings = settings

    def run(self) -> None:
        try:
            runner = SubprocessRunner()
            locator = PathToolLocator()
            ffmpeg = locator.which("ffmpeg")
            ffprobe = locator.which("ffprobe")
            if ffmpeg is None or ffprobe is None:
                raise RuntimeError("FFmpeg and ffprobe are required for frame preview")

            info = FFprobeAdapter(runner, ffprobe).read(self.source)
            dst_w, dst_h = target_dimensions(
                info.width, info.height, info.sar, self.settings.target_height
            )
            level, auto_deband, _ = resolve_denoise_level(
                self.settings.denoise, height=info.height, bitrate_kbps=info.bitrate_kbps
            )
            use_deband = self.settings.deband or auto_deband
            available = (
                detect_ffmpeg_filters(runner, ffmpeg) if level == "strong" or use_deband else None
            )
            pre_filters = choose_filter_chain(
                info.scan_type,
                deinterlace=self.settings.deinterlace,
                denoise=level,
                available_filters=available,
            )

            work = Path(tempfile.mkdtemp(prefix="reescale_frame_preview_"))
            raw_dir = work / "in"
            up_dir = work / "up"
            raw_dir.mkdir()
            up_dir.mkdir()
            raw_frame = raw_dir / "frame.png"
            before_png = work / "before.png"
            after_png = work / "after.png"

            # 1. Extract source frame (untouched) scaled with nearest-neighbour for honest "before"
            r_before = runner.run(
                (
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-ss",
                    f"{self.timestamp_s:g}",
                    "-i",
                    str(self.source),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={dst_w}:{dst_h}:flags=neighbor,setsar=1",
                    str(before_png),
                )
            )
            if not r_before.ok or not before_png.is_file():
                raise RuntimeError("Could not extract source preview frame")

            # 2. Extract preprocessed frame for engine input
            extract_cmd = [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-ss",
                f"{self.timestamp_s:g}",
                "-i",
                str(self.source),
                "-frames:v",
                "1",
            ]
            if pre_filters:
                extract_cmd.extend(("-vf", ",".join(pre_filters)))
            extract_cmd.append(str(raw_frame))
            r_raw = runner.run(extract_cmd)
            if not r_raw.ok or not raw_frame.is_file():
                raise RuntimeError("Could not preprocess preview frame")

            # 3. Upscale the single frame
            choice = resolve_engine(
                self.settings.engine,
                locator,
                binary_name=REALESRGAN_BINARY,
                env_var=REALESRGAN_ENV,
                env_path=os.environ.get(REALESRGAN_ENV),
            )
            post = [f"scale={dst_w}:{dst_h}:flags=lanczos", "setsar=1"]
            if use_deband:
                post.append(deband_filter(available))

            if choice.engine == "realesrgan" and choice.realesrgan_path is not None:
                supported = (2, 3, 4) if self.settings.model == "realesr-animevideov3" else (4,)
                scale = (
                    auto_model_scale(info.height, self.settings.target_height, supported)
                    if self.settings.scale == SCALE_AUTO
                    else self.settings.scale
                )
                ai_settings = replace(self.settings, engine="realesrgan", scale=scale)
                RealESRGANEngine(runner, choice.realesrgan_path).upscale_frames(
                    raw_dir, up_dir, ai_settings
                )
                ai_frame = up_dir / "frame.png"
                r_fit = runner.run(
                    (
                        ffmpeg,
                        "-hide_banner",
                        "-nostdin",
                        "-y",
                        "-i",
                        str(ai_frame),
                        "-vf",
                        ",".join(post),
                        str(after_png),
                    )
                )
                if not r_fit.ok or not after_png.is_file():
                    raise RuntimeError("Could not fit upscaled preview frame")
                summary = f"Preview @ {self.timestamp_s:g}s · {ai_settings.model} ({scale}x)"
            else:
                r_lanczos = runner.run(
                    (
                        ffmpeg,
                        "-hide_banner",
                        "-nostdin",
                        "-y",
                        "-i",
                        str(raw_frame),
                        "-vf",
                        ",".join(post),
                        str(after_png),
                    )
                )
                if not r_lanczos.ok or not after_png.is_file():
                    raise RuntimeError("Could not render Lanczos preview frame")
                summary = f"Preview @ {self.timestamp_s:g}s · Lanczos"

            self.ready.emit(str(before_png), str(after_png), summary)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def detect_missing_dependencies() -> tuple[bool, bool]:
    """Return ``(missing_ffmpeg, missing_realesrgan)`` for first-run setup detection."""
    locator = PathToolLocator()
    missing_ffmpeg = locator.which("ffmpeg") is None or locator.which("ffprobe") is None
    realesrgan_spec = os.environ.get(REALESRGAN_ENV) or REALESRGAN_BINARY
    realesrgan = locator.which(realesrgan_spec)
    if realesrgan is None:
        return (missing_ffmpeg, True)
    missing_models = bool(
        RealESRGANDiagnostics(SubprocessRunner()).missing_model_files(
            realesrgan, REQUIRED_MODEL_FILES
        )
    )
    return (missing_ffmpeg, missing_models)


class SetupWorker(QObject):
    """Automatically installs missing FFmpeg (Windows winget) and Real-ESRGAN + models."""

    progress = Signal(int, str)
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, *, install_ffmpeg: bool, install_ai: bool) -> None:
        super().__init__()
        self.install_ffmpeg = install_ffmpeg
        self.install_ai = install_ai

    def run(self) -> None:
        try:
            installed: list[str] = []
            if self.install_ffmpeg:
                self.progress.emit(5, "Installing FFmpeg via winget...")
                if sys.platform.startswith("win"):
                    result = SubprocessRunner().run(
                        (
                            "winget",
                            "install",
                            "--id",
                            "Gyan.FFmpeg",
                            "--exact",
                            "--accept-source-agreements",
                            "--accept-package-agreements",
                        ),
                        timeout=300.0,
                    )
                    if not result.ok:
                        raise RuntimeError(
                            "Could not install FFmpeg automatically via winget.\n"
                            "Please run `winget install --id Gyan.FFmpeg --exact` in PowerShell."
                        )
                    installed.append("FFmpeg")
                else:
                    raise RuntimeError(
                        "Please install FFmpeg with your system package manager "
                        "(e.g. `sudo apt install ffmpeg` or `brew install ffmpeg`)."
                    )

            if self.install_ai:
                release = realesrgan_release_for(sys.platform)
                dest = engine_dir(REALESRGAN_BINARY)
                if dest is None:
                    raise RuntimeError("Could not resolve user data directory for Real-ESRGAN")
                self.progress.emit(15, f"Downloading {release.name} {release.version}...")

                def on_dl(done: int, total: int) -> None:
                    expected = total or release.size_bytes
                    pct = 15 + round(min(1.0, done / max(expected, 1)) * 75)
                    self.progress.emit(
                        pct,
                        f"Downloading Real-ESRGAN + models · "
                        f"{done / 1024 / 1024:.1f}/{expected / 1024 / 1024:.1f} MiB",
                    )

                install_realesrgan(
                    release,
                    dest,
                    downloader=UrllibFileDownloader(),
                    progress=on_dl,
                )
                self.progress.emit(95, "Verified SHA-256 and extracted models")
                installed.append("Real-ESRGAN + models")

            self.progress.emit(100, "Setup complete")
            self.succeeded.emit(", ".join(installed) or "Already installed")
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
