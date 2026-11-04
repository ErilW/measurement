import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


class CameraView(QFrame):
    """Display-only camera widget.

    The input frame remains full resolution in the capture/processing path.
    A display-sized copy is created solely to keep the preview inexpensive.
    """

    def __init__(self, title="CAMERA LIVE", parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        layout = QVBoxLayout(self)
        heading = QLabel(title)
        heading.setObjectName("section")
        self.image = QLabel("Camera preview not started")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(480, 300)
        self.image.setStyleSheet(
            "background:#101828;color:#98a2b3;border-radius:8px;"
        )
        layout.addWidget(heading)
        layout.addWidget(self.image, 1)

    def set_frame(self, frame, timestamp=None):
        if frame is None:
            return

        target_w = max(2, self.image.width())
        target_h = max(2, self.image.height())
        height, width = frame.shape[:2]

        # Display-only downsampling. The original frame is not modified and is
        # still available to the controller/vision pipeline at native resolution.
        scale = min(target_w / width, target_h / height, 1.0)
        if scale < 1.0:
            preview = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            preview = frame

        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.image.setPixmap(QPixmap.fromImage(q).scaled(
            self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))
