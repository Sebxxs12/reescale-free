"""Tests for the desktop GUI package and its modules."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from reescale_free.domain.models import JobSettings, MediaInfo, ScanType
from reescale_free.gui.i18n import CATALOGUES, SUPPORTED_LANGUAGES, tr
from reescale_free.gui.presets import recommended_preset, source_verdict
from reescale_free.gui.theme import (
    DARK,
    LIGHT,
    THEMES,
    build_qss,
    contrast_ratio,
    get_stylesheet,
    resolve_theme_mode,
)

pytestmark = pytest.mark.unit


def _ensure_qapp() -> object:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qtwidgets = pytest.importorskip("PySide6.QtWidgets")
    app = qtwidgets.QApplication.instance()
    if app is None:
        app = qtwidgets.QApplication([])
    return app


def test_gui_module_imports_when_pyside_is_installed() -> None:
    pytest.importorskip("PySide6")

    from reescale_free.gui import ReescaleMainWindow, UpscaleWorker, _open_path, main

    assert ReescaleMainWindow is not None
    assert UpscaleWorker is not None
    assert callable(_open_path)
    assert callable(main)


def test_gui_subcommand_is_implemented() -> None:
    from reescale_free.cli import IMPLEMENTED

    assert "gui" in IMPLEMENTED


def test_i18n_translations_and_fallbacks() -> None:
    assert "en" in SUPPORTED_LANGUAGES
    assert "es" in SUPPORTED_LANGUAGES
    assert tr("action.start") == "Start upscale"
    assert tr("action.start", lang="es") == "Iniciar reescalado"
    assert tr("action.start", lang="fr") == "Start upscale"
    assert tr("unknown.key.example") == "unknown.key.example"
    assert set(CATALOGUES["en"]) == set(CATALOGUES["es"])


def test_theme_stylesheet_is_non_empty() -> None:
    qss = get_stylesheet()
    assert "QMainWindow" in qss
    assert "#primary" in qss


def test_main_window_instantiates_offscreen() -> None:
    _ensure_qapp()
    from reescale_free.gui import ReescaleMainWindow

    window = ReescaleMainWindow(check_engine=False, persist=False)
    try:
        assert window.windowTitle() == "reescale_free"
        assert window.engine.currentText() == "auto"
        assert window.target.value() == 1080
        assert not window.open_output_button.isEnabled()
        assert not window.open_folder_button.isEnabled()
        assert window.styleSheet() != ""
    finally:
        window.close()


def test_upscale_worker_initializes_offscreen(tmp_path: Path) -> None:
    _ensure_qapp()
    from reescale_free.gui import UpscaleWorker

    worker = UpscaleWorker(
        tmp_path / "in.mp4",
        tmp_path / "out.mkv",
        JobSettings(),
        realesrgan_path=None,
        rife_path=None,
    )
    assert worker.source == tmp_path / "in.mp4"
    assert worker.output == tmp_path / "out.mkv"


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_theme_tokens_meet_wcag_aa_contrast(mode: str) -> None:
    tokens = THEMES[mode]
    assert contrast_ratio(tokens.text, tokens.bg) >= 4.5
    assert contrast_ratio(tokens.text, tokens.surface) >= 4.5
    assert contrast_ratio(tokens.text_muted, tokens.bg) >= 4.5
    assert contrast_ratio(tokens.text_muted, tokens.surface) >= 4.5
    assert contrast_ratio(tokens.accent_text, tokens.accent) >= 4.5


def test_build_qss_uses_sakura_accent_and_focus_rings() -> None:
    dark_qss = build_qss(DARK)
    light_qss = build_qss(LIGHT)
    assert DARK.accent in dark_qss
    assert DARK.secondary in dark_qss
    assert LIGHT.accent in light_qss
    assert ":focus" in dark_qss
    assert "Noto Sans JP" in dark_qss
    assert resolve_theme_mode("dark") == "dark"
    assert resolve_theme_mode("light") == "light"


def test_all_svg_icons_load_non_null_offscreen() -> None:
    _ensure_qapp()
    from reescale_free.gui.icons import ICON_NAMES, app_icon, load_icon

    for name in ICON_NAMES:
        icon = load_icon(name, DARK.accent)
        assert not icon.isNull(), f"icon {name!r} failed to load"
    assert not app_icon(DARK.accent).isNull()


def test_main_window_toggles_between_dark_and_light_themes() -> None:
    _ensure_qapp()
    from reescale_free.gui import ReescaleMainWindow

    window = ReescaleMainWindow(theme_mode="dark", check_engine=False, persist=False)
    try:
        assert window.theme_mode == "dark"
        assert DARK.bg in window.styleSheet()
        window.toggle_theme()
        assert window.theme_mode == "light"
        assert LIGHT.bg in window.styleSheet()
        window.toggle_theme()
        assert window.theme_mode == "dark"
    finally:
        window.close()


def test_presets_and_source_verdict_helpers() -> None:
    compressed = MediaInfo(
        path=Path("ep.mp4"),
        width=640,
        height=360,
        fps=30.0,
        duration_s=120.0,
        codec="h264",
        pix_fmt="yuv420p",
        bitrate_kbps=139,
    )
    assert recommended_preset(compressed) == "compressed"
    assert "360p" in source_verdict(compressed)
    assert "139 kb/s" in source_verdict(compressed)

    dvd = MediaInfo(
        path=Path("dvd.mkv"),
        width=720,
        height=480,
        fps=29.97,
        duration_s=120.0,
        codec="mpeg2video",
        pix_fmt="yuv420p",
        scan_type=ScanType.INTERLACED,
    )
    assert recommended_preset(dvd) == "dvd"


def test_u3_three_zone_layout_presets_resolution_and_advanced_drawer() -> None:
    _ensure_qapp()
    from reescale_free.gui import ReescaleMainWindow

    window = ReescaleMainWindow(theme_mode="dark", check_engine=False)
    try:
        assert window.zone1_stack.currentIndex() == 0
        assert window.advanced_drawer.isHidden()

        window.select_preset("compressed")
        settings = window.build_job_settings()
        assert settings.denoise == "medium"
        assert settings.deband is True
        assert settings.engine == "auto"

        window.set_target_height(2160)
        assert window.target.value() == 2160
        assert window.resolution_buttons[2160].isChecked()

        window.advanced_toggle.setChecked(True)
        assert not window.advanced_drawer.isHidden()
    finally:
        window.close()


def test_u4_split_compare_widget_zoom_and_nearest_neighbour() -> None:
    _ensure_qapp()
    from PySide6.QtGui import QPixmap

    from reescale_free.gui.widgets.split_viewer import SplitCompareWidget

    viewer = SplitCompareWidget()
    try:
        before = QPixmap(64, 36)
        after = QPixmap(128, 72)
        viewer.set_images(before, after)
        assert viewer.canvas.split_ratio == 0.5
        assert not viewer.canvas.uses_nearest_neighbour

        viewer.slider.setValue(25)
        assert viewer.canvas.split_ratio == pytest.approx(0.25)

        viewer.set_zoom(3.0)
        assert viewer.canvas.uses_nearest_neighbour
        assert "300%" in viewer.zoom_label.text()
        assert "nearest" in viewer.zoom_label.text()

        viewer.reset_view()
        assert viewer.canvas.zoom == 1.0
        assert viewer.canvas.split_ratio == 0.5
    finally:
        viewer.close()


def test_u5_u6_u7_language_toggle_mascot_and_queue(tmp_path: Path) -> None:
    _ensure_qapp()
    from reescale_free.gui import ReescaleMainWindow

    window = ReescaleMainWindow(theme_mode="dark", lang="en", check_engine=False, persist=False)
    try:
        assert not window.mascot_label.pixmap().isNull()
        assert "待機中" in window.status.text()

        window.toggle_language()
        assert window.lang == "es"
        assert window.run_button.text() == "Reescalar"
        assert window.drop_headline.text() == "Arrastra un episodio aquí"

        f1 = tmp_path / "ep01.mp4"
        f2 = tmp_path / "ep02.mp4"
        f1.write_bytes(b"a")
        f2.write_bytes(b"b")
        window.add_to_queue([f1, f2])
        assert len(window.queue_paths) == 2
        assert not window.queue_panel.isHidden()

        window.queue_list.setCurrentRow(1)
        window.remove_selected_queue_item()
        assert len(window.queue_paths) == 1
        assert window.queue_panel.isHidden()

        # Verify optimal RTX 4060 advanced defaults and visual 4-step indicator
        settings = window.build_job_settings()
        assert settings.frame_format == "jpg"
        assert settings.chunk_size == 250
        assert settings.dedup is True
        window._set_stage("upscale", "AI upscaling chunk 1/4")
        assert window.step_chips["extract"].objectName() == "stepDone"
        assert window.step_chips["upscale"].objectName() == "stepActive"
        assert window.step_chips["encode"].objectName() == "chip"
    finally:
        window.close()


def test_app_ico_bgm_synthesizer_and_setup_wizard_offscreen(tmp_path: Path) -> None:
    import wave

    from reescale_free.gui.bgm import SAMPLE_RATE, synthesize_sakura_loop_wav

    ico = Path("src/reescale_free/gui/assets/icons/app-icon.ico")
    assert ico.is_file()
    raw = ico.read_bytes()
    assert raw[:4] == b"\x00\x00\x01\x00"  # valid Windows ICO header

    wav_path = synthesize_sakura_loop_wav(tmp_path / "bgm.wav")
    assert wav_path.is_file()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE
        assert wf.getnframes() > SAMPLE_RATE * 10

    _ensure_qapp()
    from reescale_free.gui.setup_wizard import SetupWizardWindow

    wizard = SetupWizardWindow(autoplay_bgm=False)
    try:
        assert not wizard.windowIcon().isNull()
        assert wizard.chk_desktop.isChecked()
        wizard.toggle_bgm()
        assert wizard.bgm.is_muted
    finally:
        wizard.close()
