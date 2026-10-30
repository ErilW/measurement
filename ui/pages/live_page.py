from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QFrame, QTableWidget
from ui.widgets.camera_view import CameraView

class LivePage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera = CameraView("CAMERA LIVE")
        left.addWidget(self.camera, 1)
        controls = QHBoxLayout()
        self.start = QPushButton("Start Camera")
        self.stop = QPushButton("Stop Camera")
        self.stop.setEnabled(False)
        self.start.clicked.connect(controller.start_camera)
        self.stop.clicked.connect(controller.stop_camera)
        controls.addWidget(self.start)
        controls.addWidget(self.stop)
        left.addLayout(controls)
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
        right.addWidget(QLabel("Live geometric identity matching will be implemented in a later milestone."))
        root.addWidget(panel, 3)
        controller.frame_ready.connect(self.camera.set_frame)
        controller.camera_error.connect(self.status.setText)
        controller.camera_state_changed.connect(self._state)

    def _state(self, connected):
        self.start.setEnabled(not connected)
        self.stop.setEnabled(connected)

    def on_activated(self):
        pass
