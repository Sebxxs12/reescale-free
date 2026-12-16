"""Smoke tests for the optional desktop GUI entry point."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_gui_module_imports_when_pyside_is_installed() -> None:
    pytest.importorskip("PySide6")

    from reescale_free.gui import ReescaleMainWindow

    assert ReescaleMainWindow is not None


def test_gui_subcommand_is_implemented() -> None:
    from reescale_free.cli import IMPLEMENTED

    assert "gui" in IMPLEMENTED
