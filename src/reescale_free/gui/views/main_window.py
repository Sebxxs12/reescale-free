"""Minimalist 3-zone main window for the reescale_free desktop GUI (U3)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

try:
    from PySide6.QtCore import QSettings, Qt, QThread, QTimer, QUrl
    from PySide6.QtGui import QCloseEvent, QDesktopServices, QDragEnterEvent, QDropEvent, QPixmap
    from PySide6.QtWidgets import (
        QButtonGroup,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListWidget,
        QMainWindow,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QSpinBox,
        QStackedWidget,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - optional GUI dependency
    raise ImportError(
        'PySide6 is required for the desktop GUI; install it with `pip install -e ".[gui]"`'
    ) from exc

from ...adapters.ffprobe import FFprobeAdapter, FFprobeError
from ...adapters.runner import SubprocessRunner
from ...adapters.tools import PathToolLocator
from ...config.engines import realesrgan_release_for
from ...domain.models import SCALE_AUTO, JobSettings, MediaInfo
from ..i18n import tr
from ..icons import app_icon, load_icon, load_pixmap
from ..presets import (
    PRESETS_BY_KEY,
    TARGET_RESOLUTIONS,
    UI_PRESETS,
    recommended_preset,
    source_verdict,
)
from ..theme import build_qss, get_tokens, load_fonts, resolve_theme_mode
from ..widgets.split_viewer import SplitCompareWidget
from ..worker import (
    PreviewFrameWorker,
    SetupWorker,
    UpscaleWorker,
    detect_engine_status,
    detect_missing_dependencies,
)


class ReescaleMainWindow(QMainWindow):
    def __init__(
        self,
        *,
        theme_mode: str = "system",
        lang: str = "en",
        check_engine: bool = True,
        persist: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("reescale_free")
        self.resize(1040, 720)
        self.setAcceptDrops(True)
        self.source_path: Path | None = None
        self.output_path: Path | None = None
        self.media_info: MediaInfo | None = None
        self.worker_thread: QThread | None = None
        self.worker: UpscaleWorker | None = None
        self.preview_thread: QThread | None = None
        self.preview_worker: PreviewFrameWorker | None = None
        self.setup_thread: QThread | None = None
        self.setup_worker: SetupWorker | None = None
        self.queue_paths: list[Path] = []
        self._queue_index: int = -1
        self._last_folder: str = ""
        self._persist = persist
        self.lang = lang
        self.theme_mode = resolve_theme_mode(theme_mode)
        self.active_preset = "clean"
        self._doctor_report = ""
        load_fonts()
        self._build_ui()
        self.select_preset("clean")
        if self._persist:
            self._load_settings()
        self.set_language(self.lang)
        self.set_theme(self.theme_mode)
        if check_engine:
            self.refresh_engine_badge(run_smoke=False)
            QTimer.singleShot(350, self._check_first_run_setup)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        # --- Header ---
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        self.title_label = QLabel("reescale_free")
        self.title_label.setObjectName("title")
        self.subtitle_label = QLabel("Anime AI upscaler · FFmpeg + Real-ESRGAN")
        self.subtitle_label.setObjectName("subtitle")
        title_box.addWidget(self.title_label)
        title_box.addWidget(self.subtitle_label)
        header.addLayout(title_box, 1)

        self.lang_button = QPushButton("ES")
        self.lang_button.setToolTip("Switch language (English / Español)")
        self.lang_button.clicked.connect(self.toggle_language)
        header.addWidget(self.lang_button)

        self.theme_button = QPushButton("Light")
        self.theme_button.setToolTip("Toggle dark / light theme")
        self.theme_button.clicked.connect(self.toggle_theme)
        header.addWidget(self.theme_button)
        root.addLayout(header)

        # --- Zone 1: Drop zone (empty) / File card + Previews (loaded) ---
        self.zone1_stack = QStackedWidget()

        drop_page = QFrame()
        drop_page.setObjectName("dropZone")
        drop_layout = QVBoxLayout(drop_page)
        drop_layout.setContentsMargins(24, 28, 24, 28)
        drop_layout.setSpacing(10)
        drop_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.mascot_label = QLabel()
        self.mascot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop_layout.addWidget(self.mascot_label)

        self.drop_headline = QLabel("Drop an episode here")
        self.drop_headline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_headline.setStyleSheet("font-size: 18px; font-weight: 700;")
        self.drop_hint = QLabel("MP4, MKV, MOV, WebM · or browse from disk")
        self.drop_hint.setObjectName("subtitle")
        self.drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source_button = QPushButton("Choose video")
        self.source_button.clicked.connect(self.choose_source)
        drop_layout.addWidget(self.drop_headline)
        drop_layout.addWidget(self.drop_hint)
        drop_layout.addWidget(self.source_button, 0, Qt.AlignmentFlag.AlignCenter)
        self.zone1_stack.addWidget(drop_page)

        loaded_page = QWidget()
        loaded_layout = QVBoxLayout(loaded_page)
        loaded_layout.setContentsMargins(0, 0, 0, 0)
        loaded_layout.setSpacing(10)

        card = QFrame()
        card.setObjectName("card")
        card_row = QHBoxLayout(card)
        card_row.setContentsMargins(14, 10, 14, 10)
        card_row.setSpacing(12)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(4)
        self.file_name_label = QLabel("")
        self.file_name_label.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.file_meta_label = QLabel("")
        self.file_meta_label.setObjectName("subtitle")
        meta_col.addWidget(self.file_name_label)
        meta_col.addWidget(self.file_meta_label)
        card_row.addLayout(meta_col, 1)

        self.verdict_chip = QLabel("")
        self.verdict_chip.setObjectName("chip")
        card_row.addWidget(self.verdict_chip)

        self.preview_at = QDoubleSpinBox()
        self.preview_at.setRange(0.0, 86400.0)
        self.preview_at.setDecimals(1)
        self.preview_at.setValue(1.0)
        self.preview_at.setSuffix(" s")
        self.preview_at.setToolTip("Timestamp for single-frame before/after preview")
        card_row.addWidget(self.preview_at)

        self.preview_frame_button = QPushButton("Preview frame")
        self.preview_frame_button.clicked.connect(self.start_frame_preview)
        card_row.addWidget(self.preview_frame_button)

        self.change_source_button = QPushButton("Change")
        self.change_source_button.clicked.connect(self.choose_source)
        card_row.addWidget(self.change_source_button)
        loaded_layout.addWidget(card)

        self.split_viewer = SplitCompareWidget()
        loaded_layout.addWidget(self.split_viewer, 1)

        # Queue panel (shown when 2+ files are dropped/queued)
        self.queue_panel = QFrame()
        self.queue_panel.setObjectName("card")
        self.queue_panel.setVisible(False)
        q_layout = QVBoxLayout(self.queue_panel)
        q_layout.setContentsMargins(10, 8, 10, 8)
        q_layout.setSpacing(6)
        q_header = QHBoxLayout()
        self.queue_label = self._control_label("Queue")
        self.queue_remove_button = QPushButton("Remove")
        self.queue_remove_button.clicked.connect(self.remove_selected_queue_item)
        self.queue_clear_button = QPushButton("Clear")
        self.queue_clear_button.clicked.connect(self.clear_queue)
        q_header.addWidget(self.queue_label)
        q_header.addStretch()
        q_header.addWidget(self.queue_remove_button)
        q_header.addWidget(self.queue_clear_button)
        q_layout.addLayout(q_header)
        self.queue_list = QListWidget()
        self.queue_list.setMaximumHeight(96)
        q_layout.addWidget(self.queue_list)
        loaded_layout.addWidget(self.queue_panel)

        # Compatibility labels (hidden, updated alongside split_viewer)
        self.source_preview = QLabel("Original")
        self.result_preview = QLabel("Result")
        self.source_preview.setVisible(False)
        self.result_preview.setVisible(False)

        self.zone1_stack.addWidget(loaded_page)
        root.addWidget(self.zone1_stack, 1)

        # Keep source_edit for compatibility with existing callers/tests (hidden in compact card)
        self.source_edit = QLineEdit()
        self.source_edit.setVisible(False)

        # --- Zone 2: Presets + Target resolution segmented control ---
        zone2 = QHBoxLayout()
        zone2.setSpacing(12)

        preset_box = QVBoxLayout()
        preset_box.setSpacing(6)
        self.preset_heading = self._control_label("Preset")
        preset_box.addWidget(self.preset_heading)
        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)
        self.preset_buttons: dict[str, QPushButton] = {}
        for preset in UI_PRESETS:
            btn = QPushButton(preset.label_en)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, k=preset.key: self.select_preset(k))
            self.preset_group.addButton(btn)
            self.preset_buttons[preset.key] = btn
            preset_row.addWidget(btn)
        preset_box.addLayout(preset_row)
        zone2.addLayout(preset_box, 1)

        res_box = QVBoxLayout()
        res_box.setSpacing(6)
        self.target_heading = self._control_label("Target resolution")
        res_box.addWidget(self.target_heading)
        res_row = QHBoxLayout()
        res_row.setSpacing(6)
        self.resolution_group = QButtonGroup(self)
        self.resolution_group.setExclusive(True)
        self.resolution_buttons: dict[int, QPushButton] = {}
        for label, height in TARGET_RESOLUTIONS:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, h=height: self.set_target_height(h))
            self.resolution_group.addButton(btn)
            self.resolution_buttons[height] = btn
            res_row.addWidget(btn)
        res_box.addLayout(res_row)
        zone2.addLayout(res_box)
        root.addLayout(zone2)

        # --- Zone 3: Collapsible Advanced Drawer ---
        drawer_header = QHBoxLayout()
        self.advanced_toggle = QPushButton("Advanced settings")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setChecked(False)
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        drawer_header.addWidget(self.advanced_toggle)
        drawer_header.addStretch()
        root.addLayout(drawer_header)

        self.advanced_drawer = QFrame()
        self.advanced_drawer.setObjectName("card")
        self.advanced_drawer.setVisible(False)
        adv = QGridLayout(self.advanced_drawer)
        adv.setContentsMargins(14, 12, 14, 12)
        adv.setHorizontalSpacing(12)
        adv.setVerticalSpacing(8)

        self.engine = QComboBox()
        self.engine.addItems(["auto", "realesrgan", "lanczos"])
        self.model = QComboBox()
        self.model.addItems(
            ["realesr-animevideov3", "realesrgan-x4plus-anime", "realesrgan-x4plus"]
        )
        self.scale = QComboBox()
        self.scale.addItems(["auto", "2", "3", "4"])
        self.denoise = QComboBox()
        self.denoise.addItems(["off", "light", "medium", "strong", "auto"])
        self.deband = QCheckBox("Deband before 10-bit encode")
        self.target = QSpinBox()
        self.target.setRange(240, 4320)
        self.target.setValue(1080)
        self.target.setSuffix(" px")
        self.codec = QComboBox()
        self.codec.addItems(["libx265", "hevc_nvenc", "libx264", "h264_nvenc"])
        self.codec.setToolTip(
            "hevc_nvenc uses NVIDIA GPU (~3x faster than libx265 CPU, slightly larger files)"
        )
        self.crf = QSpinBox()
        self.crf.setRange(0, 51)
        self.crf.setValue(18)
        self.interpolation = QComboBox()
        self.interpolation.addItems(["off", "rife"])
        self.interpolation_scale = QSpinBox()
        self.interpolation_scale.setRange(2, 4)
        self.interpolation_scale.setValue(2)
        self.tile_size = QSpinBox()
        self.tile_size.setRange(0, 2048)
        self.tile_size.setValue(0)
        self.gpu_id = QSpinBox()
        self.gpu_id.setRange(0, 16)
        self.gpu_id.setValue(0)
        self.frame_format = QComboBox()
        self.frame_format.addItems(["jpg", "png"])
        self.frame_format.setToolTip(
            "jpg is ~67% faster on disk with minimal loss; png is lossless"
        )
        self.chunk_size = QSpinBox()
        self.chunk_size.setRange(50, 2000)
        self.chunk_size.setSingleStep(50)
        self.chunk_size.setValue(250)
        self.dedup = QCheckBox("Skip duplicate frames (faster on anime)")
        self.dedup.setChecked(True)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Output file...")
        self.output_edit.setReadOnly(True)
        self.output_button = QPushButton("Choose output")
        self.output_button.clicked.connect(self.choose_output)

        adv.addWidget(self._control_label("Engine"), 0, 0)
        adv.addWidget(self.engine, 0, 1)
        adv.addWidget(self._control_label("Model"), 0, 2)
        adv.addWidget(self.model, 0, 3)
        adv.addWidget(self._control_label("Scale"), 0, 4)
        adv.addWidget(self.scale, 0, 5)

        adv.addWidget(self._control_label("Denoise"), 1, 0)
        adv.addWidget(self.denoise, 1, 1)
        adv.addWidget(self._control_label("Codec"), 1, 2)
        adv.addWidget(self.codec, 1, 3)
        adv.addWidget(self._control_label("CRF"), 1, 4)
        adv.addWidget(self.crf, 1, 5)

        adv.addWidget(self._control_label("Interpolation"), 2, 0)
        adv.addWidget(self.interpolation, 2, 1)
        adv.addWidget(self._control_label("Interp scale"), 2, 2)
        adv.addWidget(self.interpolation_scale, 2, 3)
        adv.addWidget(self._control_label("Tile / GPU"), 2, 4)
        tile_gpu = QHBoxLayout()
        tile_gpu.setSpacing(6)
        tile_gpu.addWidget(self.tile_size)
        tile_gpu.addWidget(self.gpu_id)
        adv.addLayout(tile_gpu, 2, 5)

        adv.addWidget(self._control_label("Target"), 3, 0)
        adv.addWidget(self.target, 3, 1)
        adv.addWidget(self._control_label("Temp format"), 3, 2)
        adv.addWidget(self.frame_format, 3, 3)
        adv.addWidget(self._control_label("Chunk frames"), 3, 4)
        adv.addWidget(self.chunk_size, 3, 5)

        adv.addWidget(self.deband, 4, 0, 1, 2)
        adv.addWidget(self.dedup, 4, 2, 1, 2)
        out_row = QHBoxLayout()
        out_row.addWidget(self.output_edit, 1)
        out_row.addWidget(self.output_button)
        adv.addLayout(out_row, 4, 4, 1, 2)

        root.addWidget(self.advanced_drawer)

        # --- Visual step-by-step pipeline indicator ---
        step_row = QHBoxLayout()
        step_row.setSpacing(8)
        self.step_chips: dict[str, QLabel] = {}
        for key, label in (
            ("extract", "1. Extract"),
            ("upscale", "2. AI Upscale"),
            ("encode", "3. Encode"),
            ("concat", "4. Merge"),
        ):
            chip = QLabel(label)
            chip.setObjectName("chip")
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.step_chips[key] = chip
            step_row.addWidget(chip, 1)
        root.addLayout(step_row)

        # --- Progress + Status ---
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.status = QLabel("Ready · 待機中")
        self.status.setObjectName("status")
        root.addWidget(self.status)

        # --- Bottom bar: Engine badge + Fix + Open + Primary Upscale ---
        bottom = QHBoxLayout()
        bottom.setSpacing(10)

        self.engine_badge = QLabel("Checking AI engine...")
        self.engine_badge.setObjectName("badgeWarn")
        self.fix_button = QPushButton("Check / Fix")
        self.fix_button.clicked.connect(self.run_doctor_dialog)

        self.open_output_button = QPushButton("Open result")
        self.open_output_button.setEnabled(False)
        self.open_output_button.clicked.connect(self.open_output)
        self.open_folder_button = QPushButton("Open folder")
        self.open_folder_button.setEnabled(False)
        self.open_folder_button.clicked.connect(self.open_folder)

        self.run_button = QPushButton("Upscale")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.start_upscale)

        bottom.addWidget(self.engine_badge)
        bottom.addWidget(self.fix_button)
        bottom.addStretch()
        bottom.addWidget(self.open_output_button)
        bottom.addWidget(self.open_folder_button)
        bottom.addWidget(self.run_button)
        root.addLayout(bottom)

        self.set_target_height(1080)
        self.setCentralWidget(central)

    def _control_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("controlLabel")
        return label

    def _toggle_advanced(self, expanded: bool) -> None:
        self.advanced_drawer.setVisible(expanded)

    def select_preset(self, key: str) -> None:
        preset = PRESETS_BY_KEY.get(key)
        if preset is None:
            return
        self.active_preset = key
        if key in self.preset_buttons:
            self.preset_buttons[key].setChecked(True)
        self.engine.setCurrentText(preset.engine)
        self.model.setCurrentText(preset.model)
        self.scale.setCurrentText("auto" if preset.scale == SCALE_AUTO else str(preset.scale))
        self.denoise.setCurrentText(preset.denoise)
        self.deband.setChecked(preset.deband)
        self.codec.setCurrentText(preset.codec)
        self.crf.setValue(preset.crf)

    def set_target_height(self, height: int) -> None:
        self.target.setValue(height)
        if height in self.resolution_buttons:
            self.resolution_buttons[height].setChecked(True)

    def refresh_engine_badge(self, *, run_smoke: bool = False) -> None:
        ready, text, report = detect_engine_status(run_smoke=run_smoke)
        self._doctor_report = report
        self.engine_badge.setText(text)
        self.engine_badge.setObjectName("badgeReady" if ready else "badgeWarn")
        self.fix_button.setVisible(not ready or run_smoke)
        self.style().unpolish(self.engine_badge)
        self.style().polish(self.engine_badge)

    def run_doctor_dialog(self) -> None:
        missing_ffmpeg, missing_ai = detect_missing_dependencies()
        if missing_ffmpeg or missing_ai:
            self._prompt_auto_setup(missing_ffmpeg=missing_ffmpeg, missing_ai=missing_ai)
            return
        self.refresh_engine_badge(run_smoke=True)
        QMessageBox.information(
            self,
            "AI Engine Diagnostics",
            self._doctor_report or self.engine_badge.text(),
        )

    def _check_first_run_setup(self) -> None:
        missing_ffmpeg, missing_ai = detect_missing_dependencies()
        if missing_ffmpeg or missing_ai:
            self._prompt_auto_setup(missing_ffmpeg=missing_ffmpeg, missing_ai=missing_ai)

    def _prompt_auto_setup(self, *, missing_ffmpeg: bool, missing_ai: bool) -> None:
        items: list[str] = []
        if missing_ffmpeg:
            items.append("• FFmpeg (via winget: Gyan.FFmpeg)")
        if missing_ai:
            try:
                rel = realesrgan_release_for(sys.platform)
                size_mb = rel.size_bytes / (1024 * 1024)
                items.append(
                    f"• Real-ESRGAN + anime models ({rel.version}, {size_mb:.1f} MiB)\n  {rel.url}"
                )
            except ValueError:
                items.append("• Real-ESRGAN ncnn-vulkan + models")

        if self.lang == "es":
            title = "Configuración inicial automática"
            body = (
                "Faltan componentes para reescalar con IA:\n\n"
                + "\n".join(items)
                + "\n\n¿Descargar e instalar automáticamente ahora (con verificación SHA-256)?"
            )
        else:
            title = "Automatic first-run setup"
            body = (
                "Missing components required for AI upscaling:\n\n"
                + "\n".join(items)
                + "\n\nDownload and install them automatically now (SHA-256 verified)?"
            )

        reply = QMessageBox.question(
            self,
            title,
            body,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._start_auto_setup(install_ffmpeg=missing_ffmpeg, install_ai=missing_ai)

    def _start_auto_setup(self, *, install_ffmpeg: bool, install_ai: bool) -> None:
        self.run_button.setEnabled(False)
        self.fix_button.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Installing components · 処理中")
        self.setup_thread = QThread(self)
        self.setup_worker = SetupWorker(install_ffmpeg=install_ffmpeg, install_ai=install_ai)
        self.setup_worker.moveToThread(self.setup_thread)
        self.setup_thread.started.connect(self.setup_worker.run)
        self.setup_worker.progress.connect(self._set_progress)
        self.setup_worker.succeeded.connect(self._setup_succeeded)
        self.setup_worker.failed.connect(self._setup_failed)
        self.setup_thread.start()

    def _setup_succeeded(self, summary: str) -> None:
        self.run_button.setEnabled(True)
        self.fix_button.setEnabled(True)
        self.progress.setValue(100)
        self.refresh_engine_badge(run_smoke=False)
        self.status.setText(f"Installed: {summary} · 完了")
        QMessageBox.information(
            self,
            "Setup complete",
            f"Installed successfully: {summary}.\nYou are ready to upscale with AI.",
        )
        if self.setup_thread is not None:
            self.setup_thread.quit()

    def _setup_failed(self, message: str) -> None:
        self.run_button.setEnabled(True)
        self.fix_button.setEnabled(True)
        self.status.setText("Setup failed · エラー")
        QMessageBox.warning(self, "Automatic setup failed", message)
        if self.setup_thread is not None:
            self.setup_thread.quit()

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
        self.advanced_toggle.setIcon(load_icon("sliders", tokens.text))
        self.run_button.setIcon(load_icon("play", tokens.accent_text))
        self.open_folder_button.setIcon(load_icon("folder", tokens.text))
        self.mascot_label.setPixmap(load_pixmap("mascot", tokens.accent, size=88))
        self.split_viewer.set_accent(tokens.accent)

    def toggle_theme(self) -> None:
        self.set_theme("light" if self.theme_mode == "dark" else "dark")

    def set_language(self, lang: str) -> None:
        self.lang = "es" if lang == "es" else "en"
        self.lang_button.setText("EN" if self.lang == "es" else "ES")
        self.subtitle_label.setText(tr("app.subtitle", self.lang))
        self.drop_headline.setText(tr("drop.headline", self.lang))
        self.drop_hint.setText(tr("drop.hint", self.lang))
        self.source_button.setText(tr("input.choose", self.lang))
        self.change_source_button.setText(tr("input.change", self.lang))
        self.preview_frame_button.setText(tr("preview.frame", self.lang))
        self.preset_heading.setText(tr("preset.label", self.lang))
        self.target_heading.setText(tr("target.label", self.lang))
        self.advanced_toggle.setText(tr("advanced.toggle", self.lang))
        self.queue_label.setText(tr("queue.label", self.lang))
        self.queue_remove_button.setText(tr("queue.remove", self.lang))
        self.queue_clear_button.setText(tr("queue.clear", self.lang))
        self.fix_button.setText(tr("action.check_fix", self.lang))
        self.open_output_button.setText(tr("action.open_result", self.lang))
        self.open_folder_button.setText(tr("action.open_folder", self.lang))
        self.run_button.setText(tr("action.upscale", self.lang))
        for preset in UI_PRESETS:
            label = preset.label_es if self.lang == "es" else preset.label_en
            self.preset_buttons[preset.key].setText(label)
        step_labels = (
            {
                "extract": "1. Extraer",
                "upscale": "2. Reescalar IA",
                "encode": "3. Codificar",
                "concat": "4. Unir",
            }
            if self.lang == "es"
            else {
                "extract": "1. Extract",
                "upscale": "2. AI Upscale",
                "encode": "3. Encode",
                "concat": "4. Merge",
            }
        )
        for key, text in step_labels.items():
            self.step_chips[key].setText(text)
        self.dedup.setText(
            "Saltar frames repetidos (más rápido en anime)"
            if self.lang == "es"
            else "Skip duplicate frames (faster on anime)"
        )
        if self.media_info is not None:
            self.verdict_chip.setText(source_verdict(self.media_info, lang=self.lang))
        if self.worker_thread is None or not self.worker_thread.isRunning():
            self.status.setText(tr("status.ready", self.lang))

    def toggle_language(self) -> None:
        self.set_language("es" if self.lang == "en" else "en")

    def add_to_queue(self, paths: list[Path]) -> None:
        valid = [p for p in paths if p.is_file()]
        if not valid:
            return
        for path in valid:
            if path not in self.queue_paths:
                self.queue_paths.append(path)
                self.queue_list.addItem(f"[pending] {path.name}")
        self.queue_panel.setVisible(len(self.queue_paths) > 1)
        if self.source_path is None:
            self.set_source(valid[0])

    def remove_selected_queue_item(self) -> None:
        row = self.queue_list.currentRow()
        if 0 <= row < len(self.queue_paths):
            self.queue_paths.pop(row)
            self.queue_list.takeItem(row)
            self.queue_panel.setVisible(len(self.queue_paths) > 1)

    def clear_queue(self) -> None:
        self.queue_paths.clear()
        self.queue_list.clear()
        self._queue_index = -1
        self.queue_panel.setVisible(False)

    def _load_settings(self) -> None:
        qs = QSettings("reescale_free", "desktop")
        lang = qs.value("lang")
        if isinstance(lang, str) and lang in {"en", "es"}:
            self.lang = lang
        theme = qs.value("theme")
        if isinstance(theme, str) and theme in {"dark", "light"}:
            self.theme_mode = theme
        preset = qs.value("preset")
        if isinstance(preset, str) and preset in PRESETS_BY_KEY:
            self.select_preset(preset)
        target = qs.value("target_height")
        if isinstance(target, int) and 240 <= target <= 4320:
            self.set_target_height(target)
        last_folder = qs.value("last_folder")
        if isinstance(last_folder, str):
            self._last_folder = last_folder

    def _save_settings(self) -> None:
        if not self._persist:
            return
        qs = QSettings("reescale_free", "desktop")
        qs.setValue("lang", self.lang)
        qs.setValue("theme", self.theme_mode)
        qs.setValue("preset", self.active_preset)
        qs.setValue("target_height", self.target.value())
        qs.setValue("last_folder", self._last_folder)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_settings()
        super().closeEvent(event)

    def choose_source(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("input.choose", self.lang),
            self._last_folder,
            "Video files (*.mkv *.mp4 *.mov *.avi *.webm *.mxf);;All files (*.*)",
        )
        if path:
            selected = Path(path)
            self._last_folder = str(selected.parent)
            self.set_source(selected)

    def set_source(self, path: Path) -> None:
        self.source_path = path
        self.source_edit.setText(str(path))
        output = path.with_name(f"{path.stem}_upscaled.mkv")
        self.output_path = output
        self.output_edit.setText(str(output))
        self.file_name_label.setText(path.name)
        self.zone1_stack.setCurrentIndex(1)

        info = self._probe_source(path)
        self.media_info = info
        if info is not None:
            bitrate = f" · {info.bitrate_kbps} kb/s" if info.bitrate_kbps is not None else ""
            self.file_meta_label.setText(
                f"{info.width}×{info.height} · {info.fps:.2f} fps{bitrate} · {info.codec}"
            )
            self.verdict_chip.setText(source_verdict(info))
            self.verdict_chip.setVisible(True)
            self.select_preset(recommended_preset(info))
        else:
            self.file_meta_label.setText(str(path.parent))
            self.verdict_chip.setVisible(False)

        preview = self._extract_preview(path)
        if preview is not None:
            pixmap = QPixmap(str(preview))
            if not pixmap.isNull():
                self.split_viewer.set_images(pixmap, pixmap)
                self.source_preview.setPixmap(pixmap)

    def start_frame_preview(self) -> None:
        if self.source_path is None:
            return
        self.preview_frame_button.setEnabled(False)
        self.status.setText("Rendering 1-frame A/B preview · 処理中")
        self.preview_thread = QThread(self)
        self.preview_worker = PreviewFrameWorker(
            self.source_path,
            self.preview_at.value(),
            self.build_job_settings(),
        )
        self.preview_worker.moveToThread(self.preview_thread)
        self.preview_thread.started.connect(self.preview_worker.run)
        self.preview_worker.ready.connect(self._frame_preview_ready)
        self.preview_worker.failed.connect(self._frame_preview_failed)
        self.preview_thread.start()

    def _frame_preview_ready(self, before_path: str, after_path: str, summary: str) -> None:
        before_pm = QPixmap(before_path)
        after_pm = QPixmap(after_path)
        if not before_pm.isNull() and not after_pm.isNull():
            self.split_viewer.set_images(before_pm, after_pm)
        self.status.setText(f"{summary} · 完了")
        self.preview_frame_button.setEnabled(True)
        if self.preview_thread is not None:
            self.preview_thread.quit()

    def _frame_preview_failed(self, message: str) -> None:
        self.status.setText("Preview failed · エラー")
        self.preview_frame_button.setEnabled(True)
        QMessageBox.warning(self, "Preview failed", message)
        if self.preview_thread is not None:
            self.preview_thread.quit()

    def _probe_source(self, media: Path) -> MediaInfo | None:
        ffprobe = PathToolLocator().which("ffprobe")
        if ffprobe is None:
            return None
        try:
            return FFprobeAdapter(SubprocessRunner(), ffprobe).read(media)
        except (FFprobeError, OSError):
            return None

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

    def build_job_settings(self) -> JobSettings:
        """Build an immutable :class:`JobSettings` from the current UI controls."""
        target_height = self.target.value()
        if target_height % 2:
            target_height -= 1
        scale_text = self.scale.currentText()
        scale_val = SCALE_AUTO if scale_text == "auto" else int(scale_text)
        preset = PRESETS_BY_KEY.get(self.active_preset)
        deinterlace = preset.deinterlace if preset is not None else "auto"
        return JobSettings(
            target_height=target_height,
            engine=self.engine.currentText(),
            model=self.model.currentText(),
            scale=scale_val,
            codec=self.codec.currentText(),
            crf=self.crf.value(),
            deinterlace=deinterlace,
            denoise=self.denoise.currentText(),
            deband=self.deband.isChecked(),
            gpu_id=self.gpu_id.value(),
            tile_size=self.tile_size.value(),
            frame_format=self.frame_format.currentText(),
            chunk_size=self.chunk_size.value(),
            dedup=self.dedup.isChecked(),
            interpolation=self.interpolation.currentText(),
            interpolation_scale=self.interpolation_scale.value(),
        )

    def start_upscale(self) -> None:
        if self.source_path is None:
            QMessageBox.warning(self, "Missing input", "Choose a source video first.")
            return
        if self.output_path is None:
            QMessageBox.warning(self, "Missing output", "Choose an output file first.")
            return

        settings = self.build_job_settings()

        self.run_button.setEnabled(False)
        self.open_output_button.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Processing · 処理中")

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
        self.worker.stage.connect(self._set_stage)
        self.worker.progress.connect(self._set_progress)
        self.worker.preview.connect(self._set_result_preview)
        self.worker.succeeded.connect(self._job_succeeded)
        self.worker.failed.connect(self._job_failed)
        self.worker_thread.start()

    def _set_stage(self, active_key: str, detail: str) -> None:
        order = ("extract", "upscale", "encode", "concat")
        active_idx = order.index(active_key) if active_key in order else -1
        for idx, key in enumerate(order):
            chip = self.step_chips[key]
            if idx == active_idx:
                chip.setObjectName("stepActive")
            elif idx < active_idx:
                chip.setObjectName("stepDone")
            else:
                chip.setObjectName("chip")
            self.style().unpolish(chip)
            self.style().polish(chip)
        self.status.setText(f"{detail} · 処理中")

    def _set_progress(self, percent: int, message: str) -> None:
        self.progress.setValue(percent)
        self.status.setText(f"{message} · 処理中")

    def _set_result_preview(self, frame: str) -> None:
        pixmap = QPixmap(frame)
        if not pixmap.isNull():
            before = self.split_viewer.canvas.before_pixmap
            self.split_viewer.set_images(before if not before.isNull() else pixmap, pixmap)
            self.result_preview.setPixmap(pixmap)

    def _job_succeeded(self, output: str) -> None:
        self.progress.setValue(100)
        for chip in self.step_chips.values():
            chip.setObjectName("stepDone")
            self.style().unpolish(chip)
            self.style().polish(chip)
        self.status.setText(tr("status.complete", self.lang))
        self.output_path = Path(output)
        self.run_button.setEnabled(True)
        self.open_output_button.setEnabled(True)
        self.open_folder_button.setEnabled(True)
        preview = self._extract_preview(Path(output))
        if preview is not None:
            self._set_result_preview(str(preview))
        if self.worker_thread is not None:
            self.worker_thread.quit()

    def _job_failed(self, message: str) -> None:
        self.status.setText("Error · エラー")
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
        paths = [Path(url.toLocalFile()) for url in urls if Path(url.toLocalFile()).is_file()]
        if not paths:
            return
        self._last_folder = str(paths[0].parent)
        if len(paths) > 1 or self.queue_paths:
            self.add_to_queue(paths)
        else:
            self.set_source(paths[0])


def _open_path(path: Path) -> None:
    """Open a file or folder with the system's default application."""
    if sys.platform == "win32":
        os.startfile(path)
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
