import cv2
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QDoubleSpinBox, QSpinBox, QFrame, QMessageBox
from ui.widgets.camera_view import CameraView
from camera_intrinsic_calibration import IntrinsicCalibration

class CalibrationPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.calibrator = None
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera = CameraView("CHARUCO DETECTION")
        left.addWidget(self.camera, 1)
        root.addLayout(left, 6)
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        title = QLabel("INTRINSIC CALIBRATION")
        title.setObjectName("section")
        right.addWidget(title)
        self.square = QDoubleSpinBox(); self.square.setRange(1, 200); self.square.setValue(35); self.square.setSuffix(" mm")
        self.marker = QDoubleSpinBox(); self.marker.setRange(1, 200); self.marker.setValue(20); self.marker.setSuffix(" mm")
        self.cols = QSpinBox(); self.cols.setRange(3, 20); self.cols.setValue(5)
        self.rows = QSpinBox(); self.rows.setRange(3, 20); self.rows.setValue(7)
        for label, widget in (("Square size", self.square), ("Marker size", self.marker), ("Columns", self.cols), ("Rows", self.rows)):
            right.addWidget(QLabel(label)); right.addWidget(widget)
        for label, callback in (("Detect ChArUco", self.detect), ("Capture View", self.capture), ("Remove Last", self.remove), ("Calibrate & Save", self.calibrate)):
            button = QPushButton(label); button.clicked.connect(callback); right.addWidget(button)
        self.info = QLabel("Start camera to begin.")
        self.info.setWordWrap(True)
        right.addWidget(self.info); right.addStretch(1)
        root.addWidget(panel, 4)
        controller.frame_ready.connect(self._on_frame)

    def _ensure_calibrator(self):
        if self.calibrator is None:
            self.calibrator = IntrinsicCalibration(self.square.value(), self.marker.value(), (self.cols.value(), self.rows.value()))

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.camera.isVisible():
            display = frame.copy()
            if self.calibrator:
                ok, corners, ids = self.calibrator.add_frame(frame)
                if ok:
                    cv2.aruco.drawDetectedCornersCharuco(display, corners, ids, (0, 255, 0))
            self.camera.set_frame(display)

    def detect(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "Camera", "Start camera first."); return
        self._ensure_calibrator()
        ok, corners, ids = self.calibrator.add_frame(self.latest_frame)
        self.info.setText(f"Detected {len(corners)} ChArUco corners." if ok else "Board not detected.")

    def capture(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "Camera", "Start camera first."); return
        self._ensure_calibrator()
        ok, corners, ids = self.calibrator.add_frame(self.latest_frame)
        if not ok:
            self.info.setText("Board not detected."); return
        diverse, reason = self.calibrator.check_diversity(corners, ids)
        if not diverse:
            self.info.setText(reason); return
        self.calibrator.commit_frame(corners, ids)
        self.info.setText(f"Captured {len(self.calibrator.all_charuco_corners)} views.")

    def remove(self):
        if self.calibrator and self.calibrator.all_charuco_corners:
            self.calibrator.all_charuco_corners.pop()
            self.calibrator.all_charuco_ids.pop()
            self.info.setText(f"Views: {len(self.calibrator.all_charuco_corners)}")

    def calibrate(self):
        if not self.calibrator or len(self.calibrator.all_charuco_corners) < 5:
            QMessageBox.warning(self, "Calibration", "Capture at least five diverse views."); return
        try:
            rms = self.calibrator.calibrate()
            self.calibrator.save_calibration(str(self.controller.root_dir / "camera_intrinsic_calibration.json"))
            self.info.setText(f"Saved. RMS reprojection error: {rms:.4f}px")
        except Exception as exc:
            QMessageBox.critical(self, "Calibration failed", str(exc))

    def on_activated(self):
        pass
