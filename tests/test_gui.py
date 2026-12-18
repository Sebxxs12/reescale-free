"""Tests for the desktop GUI package and its modules."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from reescale_free.domain.models import JobSettings
from reescale_free.gui.i18n import CATALOGUES, SUPPORTED_LANGUAGES, tr
from reescale_free.gui.theme import get_stylesheet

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

    window = ReescaleMainWindow()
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
