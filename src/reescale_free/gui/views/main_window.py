"""Main application window for the reescale_free desktop GUI."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

try:
    from PySide6.QtCore import Qt, QThread, QUrl
    from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent, QPixmap
    from PySide6.QtWidgets import (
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

from ...adapters.runner import SubprocessRunner
from ...adapters.tools import PathToolLocator
from ...domain.models import SCALE_AUTO, JobSettings
from ..icons import app_icon, load_icon
from ..theme import build_qss, get_tokens, load_fonts, resolve_theme_mode
from ..worker import UpscaleWorker


class ReescaleMainWindow(QMainWindow):
    def __init__(self, *, theme_mode: str = "system") -> None:
        super().__init__()
        self.setWindowTitle("reescale_free")
        self.resize(1120, 720)
        self.setAcceptDrops(True)
        self.source_path: Path | None = None
        self.output_path: Path | None = None
        self.worker_thread: QThread | None = None
        self.worker: UpscaleWorker | None = None
        self.theme_mode = resolve_theme_mode(theme_mode)
        load_fonts()
        self._build_ui()
        self.set_theme(self.theme_mode)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("REESCALE FREE")
        title.setObjectName("title")
        subtitle = QLabel("Upscale, interpolate and export media")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        self.theme_button = QPushButton("Light")
        self.theme_button.setToolTip("Toggle dark / light theme")
        self.theme_button.clicked.connect(self.toggle_theme)
        header.addWidget(self.theme_button)
        root.addLayout(header)

        file_row = QHBoxLayout()
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("Drop a video here or choose an input...")
        self.source_edit.setReadOnly(True)
        self.source_button = QPushButton("Choose video")
        self.source_button.clicked.connect(self.choose_source)
        file_row.addWidget(self.source_edit, 1)
        file_row.addWidget(self.source_button)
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
        self.set_theme(self.theme_mode)

    def set_theme(self, mode: str) -> None:
        """Apply ``'dark'``, ``'light'`` or ``'system'`` tokens, QSS and themed icons."""
        self.theme_mode = resolve_theme_mode(mode)
        tokens = get_tokens(self.theme_mode)
        self.setStyleSheet(build_qss(tokens))
        self.setWindowIcon(app_icon(tokens.accent))
        self.theme_button.setText("Light" if self.theme_mode == "dark" else "Dark")
        self.theme_button.setIcon(
            load_icon("sun" if self.theme_mode == "dark" else "moon", tokens.text)
        )
        self.source_button.setIcon(load_icon("upload", tokens.text))
        self.run_button.setIcon(load_icon("play", tokens.accent_text))
        self.open_folder_button.setIcon(load_icon("folder", tokens.text))

    def toggle_theme(self) -> None:
        self.set_theme("light" if self.theme_mode == "dark" else "dark")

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
