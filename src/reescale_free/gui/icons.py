"""Theme-tinted SVG icon loader for the desktop GUI."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICONS_DIR = Path(__file__).resolve().parent / "assets" / "icons"
ICON_NAMES = (
    "upload",
    "play",
    "folder",
    "sliders",
    "check",
    "alert",
    "close",
    "chevron-down",
    "sun",
    "moon",
    "app-icon",
    "mascot",
)


def load_pixmap(name: str, color: str, size: int = 18) -> QPixmap:
    """Render an SVG icon from ``assets/icons/`` tinted to ``color`` into a :class:`QPixmap`."""
    svg_path = ICONS_DIR / f"{name}.svg"
    if not svg_path.is_file():
        return QPixmap()
    raw = svg_path.read_text(encoding="utf-8").replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(raw.encode("utf-8")))
    if not renderer.isValid():
        return QPixmap()
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        renderer.render(painter, QRectF(0, 0, float(size), float(size)))
    finally:
        painter.end()
    return pixmap


def load_icon(name: str, color: str, size: int = 18) -> QIcon:
    """Load an SVG icon from ``assets/icons/`` and tint ``currentColor`` to ``color``."""
    pixmap = load_pixmap(name, color, size)
    return QIcon(pixmap) if not pixmap.isNull() else QIcon()


def app_icon(color: str = "#FF7AA2") -> QIcon:
    """Return the application window icon (upscale arrows + sakura petal)."""
    return load_icon("app-icon", color, size=64)
