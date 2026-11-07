"""Interactive camera viewport widget with zoom, pan, and click-to-select support."""

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF
from PySide6.QtGui import QImage, QPainter, QColor, QFont, QWheelEvent, QMouseEvent
from PySide6.QtWidgets import (
    QWidget, QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
)


class InteractiveViewport(QWidget):
    """Zoomable, pannable image viewport for camera frames.

    Supports 1x–50x zoom with scroll wheel, click-and-drag panning,
    double-click reset, and click-to-select that emits original-image
    coordinates.
    """

    image_clicked = Signal(float, float)  # orig_x, orig_y in original image pixels
    zoom_changed = Signal(float)

    _BG_COLOR = QColor("#0C111D")
    _PLACEHOLDER_COLOR = QColor("#64748B")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 300)
        self.setMouseTracking(True)

        # Image state
        self.qimage: QImage | None = None
        self.img_w: int = 0
        self.img_h: int = 0

        # View transform state
        self.zoom_scale: float = 1.0
        self.min_zoom: float = 1.0
        self.max_zoom: float = 50.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0

        # Drag state
        self._is_dragging: bool = False
        self._drag_start_pos: QPointF = QPointF()
        self._press_pos: QPointF = QPointF()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_frame(self, frame: np.ndarray | None) -> None:
        """Display a BGR numpy frame, or clear the viewport if *None*."""
        if frame is None:
            self.qimage = None
            self.img_w = 0
            self.img_h = 0
            self.update()
            return

        h, w = frame.shape[:2]
        rgb = frame[..., ::-1].copy()  # BGR → RGB, contiguous
        self.qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.img_w = w
        self.img_h = h
        self.update()

    def reset_zoom(self) -> None:
        """Reset zoom to 1× and centre the image."""
        self.zoom_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.zoom_changed.emit(self.zoom_scale)
        self.update()

    def zoom_by(self, factor: float) -> None:
        """Multiply current zoom by *factor*, clamped to [min, max]."""
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom_scale * factor))
        self.zoom_scale = new_zoom
        self.zoom_changed.emit(self.zoom_scale)
        self.update()

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------

    def view_to_image(self, vx: float, vy: float) -> tuple[float, float]:
        """Convert viewport pixel to original image pixel."""
        if self.qimage is None or self.img_w == 0 or self.img_h == 0:
            return (0.0, 0.0)
        vw, vh = self.width(), self.height()
        s0 = min(vw / self.img_w, vh / self.img_h)
        scale = s0 * self.zoom_scale
        ix = (vx - vw / 2.0 - self.pan_x) / scale + self.img_w / 2.0
        iy = (vy - vh / 2.0 - self.pan_y) / scale + self.img_h / 2.0
        return (ix, iy)

    def image_to_view(self, ix: float, iy: float) -> tuple[float, float]:
        """Convert original image pixel to viewport pixel."""
        if self.qimage is None or self.img_w == 0 or self.img_h == 0:
            return (0.0, 0.0)
        vw, vh = self.width(), self.height()
        s0 = min(vw / self.img_w, vh / self.img_h)
        scale = s0 * self.zoom_scale
        vx = (ix - self.img_w / 2.0) * scale + vw / 2.0 + self.pan_x
        vy = (iy - self.img_h / 2.0) * scale + vh / 2.0 + self.pan_y
        return (vx, vy)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_zoom_at(self, new_zoom: float, mx: float, my: float) -> None:
        """Zoom centred on mouse position (*mx*, *my* in viewport coords)."""
        new_zoom = max(self.min_zoom, min(self.max_zoom, new_zoom))
        if new_zoom == self.zoom_scale:
            return

        vw, vh = self.width(), self.height()
        # Point under cursor in image space before zoom
        old_scale = min(vw / self.img_w, vh / self.img_h) * self.zoom_scale
        new_scale = min(vw / self.img_w, vh / self.img_h) * new_zoom

        # Adjust pan so the image point under the cursor stays fixed
        self.pan_x = mx - vw / 2.0 - (mx - vw / 2.0 - self.pan_x) * new_scale / old_scale
        self.pan_y = my - vh / 2.0 - (my - vh / 2.0 - self.pan_y) * new_scale / old_scale

        self.zoom_scale = new_zoom
        self.zoom_changed.emit(self.zoom_scale)
        self.update()

    # ------------------------------------------------------------------
    # Qt events
    # ------------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Zoom in/out at mouse position."""
        if self.qimage is None:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        pos = event.position()
        self._apply_zoom_at(self.zoom_scale * factor, pos.x(), pos.y())

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Begin drag."""
        self._is_dragging = True
        self._drag_start_pos = QPointF(event.position())
        self._press_pos = QPointF(event.position())
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Pan if dragging and zoomed in."""
        if self._is_dragging and self.zoom_scale > self.min_zoom:
            delta = event.position() - self._drag_start_pos
            self.pan_x += delta.x()
            self.pan_y += delta.y()
            self._drag_start_pos = QPointF(event.position())
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Emit click if pointer barely moved, otherwise end drag."""
        if self._is_dragging:
            self._is_dragging = False
            diff = event.position() - self._press_pos
            manhattan = abs(diff.x()) + abs(diff.y())
            if manhattan < 6 and self.qimage is not None:
                ix, iy = self.view_to_image(event.position().x(), event.position().y())
                self.image_clicked.emit(ix, iy)
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Reset zoom on double-click."""
        self.reset_zoom()
        event.accept()

    def paintEvent(self, _event: object) -> None:  # noqa: N802
        """Render the image with zoom/pan transform, or a placeholder."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        vw, vh = self.width(), self.height()
        painter.fillRect(0, 0, vw, vh, self._BG_COLOR)

        if self.qimage is not None and self.img_w > 0 and self.img_h > 0:
            s0 = min(vw / self.img_w, vh / self.img_h)
            scale = s0 * self.zoom_scale

            painter.translate(vw / 2.0 + self.pan_x, vh / 2.0 + self.pan_y)
            painter.scale(scale, scale)
            painter.drawImage(
                QPointF(-self.img_w / 2.0, -self.img_h / 2.0), self.qimage
            )
        else:
            font = QFont("Segoe UI", 11)
            painter.setFont(font)
            painter.setPen(self._PLACEHOLDER_COLOR)
            painter.drawText(
                0, 0, vw, vh,
                Qt.AlignmentFlag.AlignCenter,
                "No camera feed",
            )

        painter.end()


class CameraView(QFrame):
    """Panel wrapping :class:`InteractiveViewport` with a header bar.

    The header contains a title label, zoom-out / zoom-in / reset buttons,
    and a numeric zoom label.
    """

    image_clicked = Signal(float, float)

    def __init__(self, title: str = "CAMERA LIVE", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")

        # --- Viewport ---
        self.viewport = InteractiveViewport(self)
        self.viewport.image_clicked.connect(self.image_clicked)

        # --- Header ---
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(8)

        title_label = QLabel(title)
        title_label.setObjectName("section")
        header_layout.addWidget(title_label)
        header_layout.addStretch()

        # Zoom-out button
        btn_zoom_out = QPushButton("-")
        btn_zoom_out.setObjectName("secondary")
        btn_zoom_out.setFixedSize(28, 26)
        btn_zoom_out.clicked.connect(lambda: self.viewport.zoom_by(1.0 / 1.25))
        header_layout.addWidget(btn_zoom_out)

        # Zoom label
        self._zoom_label = QLabel("1.0x")
        self._zoom_label.setMinimumWidth(44)
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._zoom_label.setStyleSheet("font-weight: bold; color: #475569;")
        header_layout.addWidget(self._zoom_label)

        # Zoom-in button
        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setObjectName("secondary")
        btn_zoom_in.setFixedSize(28, 26)
        btn_zoom_in.clicked.connect(lambda: self.viewport.zoom_by(1.25))
        header_layout.addWidget(btn_zoom_in)

        # Reset button
        btn_reset = QPushButton("Reset")
        btn_reset.setObjectName("secondary")
        btn_reset.setFixedHeight(26)
        btn_reset.clicked.connect(self.viewport.reset_zoom)
        header_layout.addWidget(btn_reset)

        # --- Main layout ---
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 10, 12, 12)
        main_layout.setSpacing(8)
        main_layout.addLayout(header_layout)
        main_layout.addWidget(self.viewport, 1)

        # --- Signals ---
        self.viewport.zoom_changed.connect(self._on_zoom_changed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_frame(self, frame: np.ndarray | None) -> None:
        """Forward a frame to the viewport."""
        self.viewport.set_frame(frame)

    def reset_zoom(self) -> None:
        """Reset viewport zoom."""
        self.viewport.reset_zoom()

    # ------------------------------------------------------------------
    # Private slots
    # ------------------------------------------------------------------

    def _on_zoom_changed(self, zoom: float) -> None:
        self._zoom_label.setText(f"{zoom:.1f}x")
