"""Design tokens, WCAG contrast helpers, font loader and QSS generator (U2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FONT_FAMILY = '"Inter", "Noto Sans JP", "Segoe UI", sans-serif'
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"


@dataclass(frozen=True)
class ThemeTokens:
    """Complete token set for a light or dark UI theme."""

    name: str
    bg: str
    surface: str
    surface_raised: str
    border: str
    text: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_text: str
    secondary: str
    success: str
    warning: str
    danger: str
    focus_ring: str
    # Spacing scale (px)
    space_xs: int = 4
    space_sm: int = 8
    space_md: int = 12
    space_lg: int = 16
    space_xl: int = 24
    # Corner radii (px)
    radius_sm: int = 10
    radius_lg: int = 14
    # Type scale (px)
    font_xs: int = 11
    font_sm: int = 12
    font_base: int = 13
    font_lg: int = 16
    font_xl: int = 20
    font_title: int = 24
    font_family: str = FONT_FAMILY


DARK = ThemeTokens(
    name="dark",
    bg="#0F1115",
    surface="#171A21",
    surface_raised="#1F242E",
    border="#2A303C",
    text="#E8EAF0",
    text_muted="#9AA3B2",
    accent="#FF7AA2",
    accent_hover="#FF94B5",
    accent_text="#0F1115",
    secondary="#6EC1FF",
    success="#4ADE80",
    warning="#FBBF24",
    danger="#F87171",
    focus_ring="#FF7AA2",
)

LIGHT = ThemeTokens(
    name="light",
    bg="#F6F7FA",
    surface="#FFFFFF",
    surface_raised="#ECEFF5",
    border="#D5DCE6",
    text="#12151C",
    text_muted="#4B5565",
    accent="#C2255C",
    accent_hover="#A61E4D",
    accent_text="#FFFFFF",
    secondary="#0F6CBD",
    success="#15803D",
    warning="#B45309",
    danger="#B91C1C",
    focus_ring="#C2255C",
)

THEMES: dict[str, ThemeTokens] = {"dark": DARK, "light": LIGHT}


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    cleaned = color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"expected #RRGGBB hex colour, got {color!r}")
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _relative_luminance(color: str) -> float:
    r, g, b = _hex_to_rgb(color)

    def _channel(value: int) -> float:
        srgb = value / 255.0
        return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4

    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def contrast_ratio(fg: str, bg: str) -> float:
    """Return the WCAG 2.1 contrast ratio between two ``#RRGGBB`` hex colours."""
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    lighter, darker = (l1, l2) if l1 >= l2 else (l2, l1)
    return (lighter + 0.05) / (darker + 0.05)


def get_tokens(mode: str = "dark") -> ThemeTokens:
    """Return :class:`ThemeTokens` for ``'dark'`` or ``'light'`` (defaulting to dark)."""
    return THEMES.get(mode.strip().lower(), DARK)


def build_qss(t: ThemeTokens) -> str:
    """Generate the entire application QSS from design tokens."""
    return f"""
QMainWindow, QWidget {{
    background: {t.bg};
    color: {t.text};
    font-family: {t.font_family};
    font-size: {t.font_base}px;
}}
#title {{
    color: {t.text};
    font-size: {t.font_title}px;
    font-weight: 800;
    letter-spacing: 1px;
}}
#subtitle, #status, #muted {{
    color: {t.text_muted};
    font-size: {t.font_sm}px;
}}
#controlLabel {{
    color: {t.text_muted};
    font-size: {t.font_sm}px;
    font-weight: 600;
}}
#card, #preview, #dropZone {{
    background: {t.surface};
    border: 1px solid {t.border};
    border-radius: {t.radius_lg}px;
    color: {t.text_muted};
}}
#dropZone:hover {{
    border: 1px solid {t.accent};
}}
#chip {{
    background: {t.surface_raised};
    border: 1px solid {t.border};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px {t.space_sm}px;
    color: {t.text};
    font-size: {t.font_sm}px;
}}
#stepActive {{
    background: {t.accent};
    border: 1px solid {t.accent};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px {t.space_md}px;
    color: {t.accent_text};
    font-size: {t.font_sm}px;
    font-weight: 700;
}}
#stepDone {{
    background: {t.surface};
    border: 1px solid {t.secondary};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px {t.space_md}px;
    color: {t.text};
    font-size: {t.font_sm}px;
    font-weight: 600;
}}
#badgeReady {{
    background: {t.surface};
    border: 1px solid {t.success};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px {t.space_md}px;
    color: {t.text};
    font-size: {t.font_sm}px;
    font-weight: 600;
}}
#badgeWarn {{
    background: {t.surface};
    border: 1px solid {t.warning};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px {t.space_md}px;
    color: {t.text};
    font-size: {t.font_sm}px;
    font-weight: 600;
}}
QLineEdit, QComboBox, QSpinBox {{
    background: {t.surface};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: {t.radius_sm}px;
    padding: {t.space_sm}px {t.space_md}px;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 2px solid {t.focus_ring};
}}
QPushButton {{
    background: {t.surface};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: {t.radius_sm}px;
    padding: {t.space_sm}px {t.space_lg}px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {t.surface_raised};
    border-color: {t.accent};
}}
QPushButton:focus {{
    border: 2px solid {t.focus_ring};
}}
QPushButton:checked {{
    background: {t.surface_raised};
    border: 2px solid {t.accent};
    color: {t.text};
}}
QPushButton:disabled {{
    color: {t.text_muted};
    background: {t.surface};
    border-color: {t.border};
}}
#primary {{
    background: {t.accent};
    color: {t.accent_text};
    font-weight: 700;
    border: 1px solid {t.accent};
}}
#primary:hover {{
    background: {t.accent_hover};
    border-color: {t.accent_hover};
}}
#primary:focus {{
    border: 2px solid {t.secondary};
}}
#primary:disabled {{
    background: {t.surface_raised};
    color: {t.text_muted};
    border-color: {t.border};
}}
QProgressBar {{
    background: {t.surface};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: {t.radius_sm}px;
    text-align: center;
    height: 22px;
    font-size: {t.font_sm}px;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {t.accent}, stop:1 {t.secondary});
    border-radius: 8px;
}}
QListWidget {{
    background: {t.surface};
    color: {t.text};
    border: 1px solid {t.border};
    border-radius: {t.radius_sm}px;
    padding: {t.space_xs}px;
}}
"""


DEFAULT_STYLESHEET = build_qss(DARK)


def get_stylesheet(mode: str = "dark") -> str:
    """Return the generated QSS stylesheet for ``mode`` (``'dark'`` or ``'light'``)."""
    return build_qss(get_tokens(mode))


def resolve_theme_mode(preference: str = "system") -> str:
    """Resolve ``'system'`` using Qt's OS colour scheme when available, else ``'dark'``."""
    pref = preference.strip().lower()
    if pref in THEMES:
        return pref
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Light:
                return "light"
    except (ImportError, AttributeError, RuntimeError):
        return "dark"
    return "dark"


def load_fonts() -> list[str]:
    """Register any bundled ``.ttf`` / ``.otf`` fonts from ``assets/fonts/`` with Qt."""
    if not FONTS_DIR.is_dir():
        return []
    try:
        from PySide6.QtGui import QFontDatabase
    except ImportError:
        return []
    loaded: list[str] = []
    for path in sorted(FONTS_DIR.iterdir()):
        if path.suffix.lower() not in {".ttf", ".otf"} or not path.is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id >= 0:
            loaded.extend(QFontDatabase.applicationFontFamilies(font_id))
    return loaded
