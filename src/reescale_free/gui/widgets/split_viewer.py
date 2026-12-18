"""Interactive before/after split-slider viewer with zoom, pan and nearest-neighbour >200%."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget


class _SplitCanvas(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(260)
        self.setMouseTracking(True)
        self.before_pixmap = QPixmap()
        self.after_pixmap = QPixmap()
        self.split_ratio = 0.5
        self.zoom = 1.0
        self.pan = QPointF(0.0, 0.0)
        self.accent_color = QColor("#FF7AA2")
        self._drag_mode: str | None = None
        self._last_pos = QPointF()

    @property
    def uses_nearest_neighbour(self) -> bool:
        return self.zoom > 2.0

    def set_images(self, before: QPixmap, after: QPixmap) -> None:
        self.before_pixmap = before
        self.after_pixmap = after
        self.update()

    def set_split_ratio(self, ratio: float) -> None:
        self.split_ratio = max(0.0, min(1.0, ratio))
        self.update()

    def set_zoom(self, zoom: float) -> None:
        self.zoom = max(1.0, min(8.0, zoom))
        if self.zoom <= 1.0:
            self.pan = QPointF(0.0, 0.0)
        self.update()

    def reset_view(self) -> None:
        self.zoom = 1.0
        self.pan = QPointF(0.0, 0.0)
        self.split_ratio = 0.5
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        factor = 1.25 if delta > 0 else 0.8
        self.set_zoom(self.zoom * factor)
        parent = self.parent()
        if isinstance(parent, SplitCompareWidget):
            parent._sync_zoom_label()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._last_pos = pos
        if event.button() == Qt.MouseButton.RightButton or (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self._drag_mode = "pan"
        else:
            self._drag_mode = "split"
            self._update_split_from_x(pos.x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_mode == "split":
            self._update_split_from_x(pos.x())
        elif self._drag_mode == "pan" and self.zoom > 1.0:
            self.pan += pos - self._last_pos
            self._last_pos = pos
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_mode = None

    def _update_split_from_x(self, x: float) -> None:
        if self.width() <= 0:
            return
        self.set_split_ratio(x / self.width())
        parent = self.parent()
        if isinstance(parent, SplitCompareWidget):
            parent._sync_slider()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#171A21"))

        if self.before_pixmap.isNull() and self.after_pixmap.isNull():
            painter.setPen(QColor("#9AA3B2"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Click 'Preview frame' to inspect Original vs AI side by side",
            )
            return

        ref = self.after_pixmap if not self.after_pixmap.isNull() else self.before_pixmap
        base_w, base_h = ref.width(), ref.height()
        if base_w <= 0 or base_h <= 0:
            return

        scale = min(self.width() / base_w, self.height() / base_h) * self.zoom
        draw_w = max(1, round(base_w * scale))
        draw_h = max(1, round(base_h * scale))
        draw_x = round((self.width() - draw_w) / 2 + self.pan.x())
        draw_y = round((self.height() - draw_h) / 2 + self.pan.y())
        target_rect = QRect(draw_x, draw_y, draw_w, draw_h)

        mode = (
            Qt.TransformationMode.FastTransformation
            if self.uses_nearest_neighbour
            else Qt.TransformationMode.SmoothTransformation
        )
        split_x = round(self.width() * self.split_ratio)

        # Draw after (right side)
        if not self.after_pixmap.isNull():
            scaled_after = self.after_pixmap.scaled(
                draw_w, draw_h, Qt.AspectRatioMode.IgnoreAspectRatio, mode
            )
            painter.save()
            painter.setClipRect(QRect(split_x, 0, self.width() - split_x, self.height()))
            painter.drawPixmap(target_rect, scaled_after)
            painter.restore()

        # Draw before (left side)
        if not self.before_pixmap.isNull():
            scaled_before = self.before_pixmap.scaled(
                draw_w, draw_h, Qt.AspectRatioMode.IgnoreAspectRatio, mode
            )
            painter.save()
            painter.setClipRect(QRect(0, 0, split_x, self.height()))
            painter.drawPixmap(target_rect, scaled_before)
            painter.restore()

        # Divider line
        painter.setPen(QPen(self.accent_color, 2))
        painter.drawLine(split_x, 0, split_x, self.height())


class SplitCompareWidget(QWidget):
    """Before/after split-slider widget with zoom readout and reset control."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.canvas = _SplitCanvas(self)
        layout.addWidget(self.canvas, 1)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.before_tag = QLabel("Original")
        self.before_tag.setObjectName("subtitle")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(self._on_slider)
        self.after_tag = QLabel("AI Result")
        self.after_tag.setObjectName("subtitle")
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("chip")
        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_view)

        controls.addWidget(self.before_tag)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.after_tag)
        controls.addWidget(self.zoom_label)
        controls.addWidget(self.reset_button)
        layout.addLayout(controls)

    def set_images(self, before: QPixmap, after: QPixmap) -> None:
        self.canvas.set_images(before, after)

    def set_accent(self, hex_color: str) -> None:
        self.canvas.accent_color = QColor(hex_color)
        self.canvas.update()

    def set_zoom(self, zoom: float) -> None:
        self.canvas.set_zoom(zoom)
        self._sync_zoom_label()

    def reset_view(self) -> None:
        self.canvas.reset_view()
        self._sync_slider()
        self._sync_zoom_label()

    def _on_slider(self, value: int) -> None:
        self.canvas.set_split_ratio(value / 100.0)

    def _sync_slider(self) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(round(self.canvas.split_ratio * 100))
        self.slider.blockSignals(False)

    def _sync_zoom_label(self) -> None:
        pct = round(self.canvas.zoom * 100)
        suffix = " · nearest" if self.canvas.uses_nearest_neighbour else ""
        self.zoom_label.setText(f"{pct}%{suffix}")
