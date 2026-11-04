from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QFrame,
    QTableWidget, QComboBox,
)
from PySide6.QtCore import Qt

from ui.widgets.camera_view import CameraView
from ui.workers.camera_worker import CAMERA_PROFILES


class LivePage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        root = QHBoxLayout(self)
        left = QVBoxLayout()

        self.camera = CameraView("CAMERA LIVE")
        left.addWidget(self.camera, 1)

        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("Capture mode"))
        self.profile_combo = QComboBox()
        for key, profile in CAMERA_PROFILES.items():
            self.profile_combo.addItem(profile["label"], key)
        profile_row.addWidget(self.profile_combo, 1)

        self.start = QPushButton("Start Camera")
        self.stop = QPushButton("Stop Camera")
        self.stop.setEnabled(False)
        self.start.clicked.connect(self._start_camera)
        self.stop.clicked.connect(controller.stop_camera)
        profile_row.addWidget(self.start)
        profile_row.addWidget(self.stop)
        left.addLayout(profile_row)

        self.capture_info = QLabel(
            "Capture profile: not started. Native capture mode is verified after "
            "the first frame."
        )
        self.capture_info.setWordWrap(True)
        self.capture_info.setStyleSheet("color:#667085;font-size:9pt;")
        left.addWidget(self.capture_info)

        root.addLayout(left, 7)

        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        title = QLabel("INSPECTION")
        title.setObjectName("section")
        self.status = QLabel("No registration selected")
        self.summary = QLabel("No live detection yet")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Hole ID", "Status"])
        right.addWidget(title)
        right.addWidget(self.status)
        right.addWidget(self.summary)
        right.addWidget(self.table, 1)
        right.addWidget(QLabel(
            "Live geometric identity matching will be implemented in a later milestone."
        ))
        root.addWidget(panel, 3)

        controller.frame_ready.connect(self.camera.set_frame)
        controller.camera_error.connect(self._show_camera_error)
        controller.camera_state_changed.connect(self._state)
        controller.camera_profile_changed.connect(self._show_profile)

    def _start_camera(self):
        self.capture_info.setText("Opening camera and negotiating native capture mode...")
        self.controller.start_camera(self.profile_combo.currentData())

    def _show_camera_error(self, message):
        self.status.setText(message)
        self.capture_info.setText("Camera profile was not confirmed. See camera error.")

    def _show_profile(self, info):
        self.capture_info.setText(
            f"Backend: {info['backend']}  |  "
            f"Actual frame: {info['actual_width']} × {info['actual_height']}  |  "
            f"Driver FPS: {info['reported_fps']:.2f}  |  "
            f"FourCC: {info['fourcc']}  |  "
            f"Requested format: {info['pixel_format_requested']}"
        )

    def _state(self, connected):
        self.start.setEnabled(not connected)
        self.stop.setEnabled(connected)
        self.profile_combo.setEnabled(not connected)
        if connected:
            self.status.setText("Camera connected")
        elif not self.status.text().startswith("Unable"):
            self.status.setText("Camera disconnected")

    def on_activated(self):
        pass
