from __future__ import annotations

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class CameraView(QFrame):
    def __init__(self, title="CAMERA LIVE", parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        layout = QVBoxLayout(self)
        heading = QLabel(title)
        heading.setObjectName("section")
        self.image = QLabel("Camera preview not started")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(480, 300)
        self.image.setStyleSheet("background:#101828;color:#98a2b3;border-radius:8px;")
        self.image.setSizePolicy(self.image.sizePolicy().Expanding, self.image.sizePolicy().Expanding)
        layout.addWidget(heading)
        layout.addWidget(self.image, 1)

    def set_frame(self, frame):
        if frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image.setPixmap(pixmap)

    def resizeEvent(self, event):
        pixmap = self.image.pixmap()
        if pixmap:
            self.image.setPixmap(pixmap.scaled(
                self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
        super().resizeEvent(event)
