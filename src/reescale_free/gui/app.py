"""Application entry point for the reescale_free desktop GUI."""

from __future__ import annotations

import sys

try:
    from PySide6.QtWidgets import QApplication
except ImportError as exc:  # pragma: no cover - optional GUI dependency
    raise ImportError(
        'PySide6 is required for the desktop GUI; install it with `pip install -e ".[gui]"`'
    ) from exc

from .icons import app_icon
from .views.main_window import ReescaleMainWindow


def _set_windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "Sebxxs12.ReescaleFree.Desktop"
        )
    except (AttributeError, OSError):
        pass


def main() -> int:
    _set_windows_app_id()
    app = QApplication.instance() or QApplication(sys.argv)
    if isinstance(app, QApplication):
        app.setWindowIcon(app_icon())
    window = ReescaleMainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
