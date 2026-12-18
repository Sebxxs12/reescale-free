"""Stylesheet definitions for the reescale_free desktop GUI."""

from __future__ import annotations

DEFAULT_STYLESHEET = """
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


def get_stylesheet() -> str:
    """Return the active QSS stylesheet for the main window."""
    return DEFAULT_STYLESHEET
