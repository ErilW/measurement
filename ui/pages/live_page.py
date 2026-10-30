from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget, QTableWidget, QTableWidgetItem
from ui.widgets.camera_view import CameraView


class LivePage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        layout = QHBoxLayout(self)
        layout.setSpacing(16)
        left = QVBoxLayout()
        self.camera = CameraView("CAMERA LIVE")
        left.addWidget(self.camera, 1)
        controls = QHBoxLayout()
        self.start_button = QPushButton("Start Camera")
        self.stop_button = QPushButton("Stop Camera")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self._stop)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        left.addLayout(controls)
        layout.addLayout(left, 7)

        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        title = QLabel("INSPECTION")
        title.setObjectName("section")
        self.template_label = QLabel("No registration selected")
        self.template_label.setObjectName("hint")
        self.summary = QLabel("0 detected")
        self.summary.setStyleSheet("font-size:24pt;font-weight:700;color:#175cd3;")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Hole ID", "Status"])
        self.table.horizontalHeader().setStretchLastSection(True)
        right.addWidget(title)
        right.addWidget(self.template_label)
        right.addWidget(self.summary)
        right.addWidget(self.table, 1)
        right.addWidget(QLabel("Live identity annotation will be enabled after registration matching is implemented."))
        layout.addWidget(panel, 3)

        self.controller.frame_ready.connect(self.camera.set_frame)
        self.controller.camera_error.connect(self._show_error)
        self.controller.camera_state_changed.connect(self._camera_state)

    def _start(self):
        self.controller.start_camera()
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def _stop(self):
        self.controller.stop_camera()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def _camera_state(self, connected):
        if not connected:
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)

    def _show_error(self, message):
        self.template_label.setText(message)

    def on_activated(self):
        pass
