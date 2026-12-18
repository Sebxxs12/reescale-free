"""Desktop GUI for reescale_free."""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

try:
    from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
    from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - optional GUI dependency
    raise ImportError(
        'PySide6 is required for the desktop GUI; install it with `pip install -e ".[gui]"`'
    ) from exc

from .adapters.disk import DiskSpaceChecker as DiskSpaceCheckerAdapter
from .adapters.ffmpeg import FFmpegCommandBuilder
from .adapters.ffprobe import FFprobeAdapter
from .adapters.idet import FFmpegIdetAdapter
from .adapters.realesrgan import RealESRGANEngine
from .adapters.rife import RIFEInterpolator
from .adapters.runner import SubprocessRunner
from .adapters.state_json import JSONStateStore
from .adapters.tools import PathToolLocator
from .app.engine import resolve_engine
from .app.upscale import upscale_lanczos, upscale_realesrgan
from .domain.models import SCALE_AUTO, JobSettings

REALESRGAN_ENV = "REESCALE_REALESRGAN"
RIFE_ENV = "REESCALE_RIFE"
REALESRGAN_BINARY = "realesrgan-ncnn-vulkan"
RIFE_BINARY = "rife-ncnn-vulkan"


class UpscaleWorker(QObject):
    started = Signal(str)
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
            builder = FFmpegCommandBuilder(ffmpeg)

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

                def report_progress(done: int, total: int) -> None:
                    percent = max(1, min(99, round(done * 100 / total)))
                    self.progress.emit(percent, f"{done}/{total} frames completed")
                    frame = (
                        self.output.parent
                        / f".{self.output.name}.reescale_free"
                        / "frames"
                        / f"frame_{done - 1:08d}.{self.settings.frame_format}"
                    )
                    if frame.exists():
                        self.preview.emit(str(frame))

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
                    interpolator=interpolator,
                    log=self.started.emit,
                )
                self.progress.emit(100, "AI upscale complete")

            self.succeeded.emit(str(self.output))
        except Exception as exc:  # noqa: BLE001 - report all worker failures in the UI
            self.failed.emit(str(exc))


class ReescaleMainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("reescale_free")
        self.resize(1120, 720)
        self.setAcceptDrops(True)
        self.source_path: Path | None = None
        self.output_path: Path | None = None
        self.worker_thread: QThread | None = None
        self.worker: UpscaleWorker | None = None
        self._build_ui()
        self._apply_theme()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = QLabel("REESCALE FREE")
        title.setObjectName("title")
        subtitle = QLabel("Upscale, interpolate and export media")
        subtitle.setObjectName("subtitle")
        root.addWidget(title)
        root.addWidget(subtitle)

        file_row = QHBoxLayout()
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("Drop a video here or choose an input...")
        self.source_edit.setReadOnly(True)
        source_button = QPushButton("Choose video")
        source_button.clicked.connect(self.choose_source)
        file_row.addWidget(self.source_edit, 1)
        file_row.addWidget(source_button)
        root.addLayout(file_row)

        previews = QHBoxLayout()
        self.source_preview = QLabel("Original")
        self.result_preview = QLabel("Result")
        for preview in (self.source_preview, self.result_preview):
            preview.setMinimumHeight(340)
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setObjectName("preview")
        previews.addWidget(self.source_preview)
        previews.addWidget(self.result_preview)
        root.addLayout(previews)

        controls = QHBoxLayout()
        self.engine = QComboBox()
        self.engine.addItems(["auto", "realesrgan", "lanczos"])
        self.target = QSpinBox()
        self.target.setRange(240, 4320)
        self.target.setValue(1080)
        self.target.setSuffix(" px")
        self.codec = QComboBox()
        self.codec.addItems(["libx265", "libx264"])
        self.crf = QSpinBox()
        self.crf.setRange(0, 51)
        self.crf.setValue(20)
        self.interpolation = QComboBox()
        self.interpolation.addItems(["off", "rife"])
        self.interpolation_scale = QSpinBox()
        self.interpolation_scale.setRange(2, 4)
        self.interpolation_scale.setValue(2)

        controls.addWidget(self._control_label("Engine"))
        controls.addWidget(self.engine)
        controls.addWidget(self._control_label("Target"))
        controls.addWidget(self.target)
        controls.addWidget(self._control_label("Codec"))
        controls.addWidget(self.codec)
        controls.addWidget(self._control_label("CRF"))
        controls.addWidget(self.crf)
        controls.addWidget(self._control_label("Interpolation"))
        controls.addWidget(self.interpolation)
        controls.addWidget(self.interpolation_scale)
        root.addLayout(controls)

        action_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Output file...")
        self.output_edit.setReadOnly(True)
        output_button = QPushButton("Choose output")
        output_button.clicked.connect(self.choose_output)
        self.run_button = QPushButton("Start upscale")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.start_upscale)
        action_row.addWidget(self.output_edit, 1)
        action_row.addWidget(output_button)
        action_row.addWidget(self.run_button)
        root.addLayout(action_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)
        self.status = QLabel("Ready")
        self.status.setObjectName("status")
        root.addWidget(self.status)

        bottom = QHBoxLayout()
        self.open_output_button = QPushButton("Open result")
        self.open_output_button.setEnabled(False)
        self.open_output_button.clicked.connect(self.open_output)
        self.open_folder_button = QPushButton("Open folder")
        self.open_folder_button.setEnabled(False)
        self.open_folder_button.clicked.connect(self.open_folder)
        bottom.addWidget(self.open_output_button)
        bottom.addWidget(self.open_folder_button)
        bottom.addStretch()
        root.addLayout(bottom)

        self.setCentralWidget(central)

    def _control_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("controlLabel")
        return label

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #10131a;
                color: #edf2f7;
                font-family: "Segoe UI";
            }
            #title {
                color: #75e6da;
                font-size: 28px;
                font-weight: 800;
                letter-spacing: 3px;
            }
            #subtitle, #status { color: #9fb0c0; }
            #controlLabel { color: #b8c7d9; }
            #preview {
                background: #171c26;
                border: 1px solid #293243;
                border-radius: 14px;
                color: #6f8094;
            }
            QLineEdit, QComboBox, QSpinBox {
                background: #1a202b;
                border: 1px solid #303a4d;
                border-radius: 8px;
                padding: 8px;
            }
            QPushButton {
                background: #252d3b;
                border: 1px solid #3b4659;
                border-radius: 8px;
                padding: 9px 14px;
            }
            QPushButton:hover { background: #303a49; }
            QPushButton:disabled { color: #667184; background: #181d26; }
            #primary {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #5de0c0, stop:1 #6e8cff);
                color: #10131a;
                font-weight: 800;
                border: none;
            }
            QProgressBar {
                background: #1a202b;
                border: 1px solid #303a4d;
                border-radius: 7px;
                text-align: center;
                height: 22px;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #5de0c0, stop:1 #6e8cff);
                border-radius: 6px;
            }
            """
        )

    def choose_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose source video",
            "",
            "Video files (*.mkv *.mp4 *.mov *.avi *.webm *.mxf);;All files (*.*)",
        )
        if path:
            self.set_source(Path(path))

    def set_source(self, path: Path) -> None:
        self.source_path = path
        self.source_edit.setText(str(path))
        output = path.with_name(f"{path.stem}_upscaled.mkv")
        self.output_path = output
        self.output_edit.setText(str(output))
        preview = self._extract_preview(path)
        if preview is not None:
            pixmap = QPixmap(str(preview))
            if not pixmap.isNull():
                self.source_preview.setPixmap(
                    pixmap.scaled(
                        self.source_preview.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

    def _extract_preview(self, media: Path) -> Path | None:
        ffmpeg = PathToolLocator().which("ffmpeg")
        if ffmpeg is None:
            return None
        preview = Path(tempfile.gettempdir()) / (f"reescale_free_preview_{media.stem}.jpg")
        result = SubprocessRunner().run(
            (
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                "1",
                "-i",
                str(media),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:-2",
                str(preview),
            )
        )
        return preview if result.ok and preview.exists() else None

    def choose_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Choose output video",
            str(self.output_path or Path("upscaled.mkv")),
            "Matroska (*.mkv);;MP4 (*.mp4)",
        )
        if path:
            self.output_path = Path(path)
            self.output_edit.setText(path)

    def start_upscale(self) -> None:
        if self.source_path is None:
            QMessageBox.warning(self, "Missing input", "Choose a source video first.")
            return
        if self.output_path is None:
            QMessageBox.warning(self, "Missing output", "Choose an output file first.")
            return

        settings = JobSettings(
            target_height=self.target.value(),
            engine=self.engine.currentText(),
            scale=SCALE_AUTO,
            codec=self.codec.currentText(),
            crf=self.crf.value(),
            interpolation=self.interpolation.currentText(),
            interpolation_scale=self.interpolation_scale.value(),
        )
        if settings.target_height % 2:
            settings = JobSettings(
                target_height=settings.target_height - 1,
                engine=settings.engine,
                scale=settings.scale,
                codec=settings.codec,
                crf=settings.crf,
                interpolation=settings.interpolation,
                interpolation_scale=settings.interpolation_scale,
            )

        self.run_button.setEnabled(False)
        self.open_output_button.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Starting...")

        self.worker_thread = QThread(self)
        self.worker = UpscaleWorker(
            self.source_path,
            self.output_path,
            settings,
            realesrgan_path=None,
            rife_path=None,
        )
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.worker.run)
        self.worker.started.connect(self.status.setText)
        self.worker.progress.connect(self._set_progress)
        self.worker.preview.connect(self._set_result_preview)
        self.worker.succeeded.connect(self._job_succeeded)
        self.worker.failed.connect(self._job_failed)
        self.worker_thread.start()

    def _set_progress(self, percent: int, message: str) -> None:
        self.progress.setValue(percent)
        self.status.setText(message)

    def _set_result_preview(self, frame: str) -> None:
        pixmap = QPixmap(frame)
        if not pixmap.isNull():
            self.result_preview.setPixmap(
                pixmap.scaled(
                    self.result_preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def _job_succeeded(self, output: str) -> None:
        self.progress.setValue(100)
        self.status.setText("Complete")
        self.output_path = Path(output)
        self.run_button.setEnabled(True)
        self.open_output_button.setEnabled(True)
        self.open_folder_button.setEnabled(True)
        preview = self._extract_preview(Path(output))
        if preview is not None:
            self._set_result_preview(str(preview))
        if self.worker_thread is not None:
            self.worker_thread.quit()

    def _set_result_preview_from_file(self, path: str) -> None:
        self._set_result_preview(path)

    def _job_failed(self, message: str) -> None:
        self.status.setText("Failed")
        self.run_button.setEnabled(True)
        QMessageBox.critical(self, "Upscale failed", message)
        if self.worker_thread is not None:
            self.worker_thread.quit()

    def open_output(self) -> None:
        if self.output_path is None:
            return
        _open_path(self.output_path)

    def open_folder(self) -> None:
        if self.output_path is None:
            return
        _open_path(self.output_path.parent)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if mime is None:
            return
        urls = mime.urls()
        if urls:
            path = Path(urls[0].toLocalFile())
            if path.is_file():
                self.set_source(path)


def _open_path(path: Path) -> None:
    """Open a file or folder with the system's default application."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = ReescaleMainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
