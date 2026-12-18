"""Application entry point for the reescale_free desktop GUI."""

from __future__ import annotations

import sys

try:
    from PySide6.QtWidgets import QApplication
except ImportError as exc:  # pragma: no cover - optional GUI dependency
    raise ImportError(
        'PySide6 is required for the desktop GUI; install it with `pip install -e ".[gui]"`'
    ) from exc

from .views.main_window import ReescaleMainWindow


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = ReescaleMainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
