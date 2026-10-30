import cv2
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QSpinBox, QDoubleSpinBox, QFrame, QMessageBox
from ui.widgets.camera_view import CameraView
from camera_intrinsic_calibration import IntrinsicCalibration


class CalibrationPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.calibrator = None
        self.current_corners = None
        self.current_ids = None
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera = CameraView("CHARUCO LIVE DETECTION")
        left.addWidget(self.camera, 1)
        root.addLayout(left, 6)

        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        title = QLabel("INTRINSIC CALIBRATION")
        title.setObjectName("section")
        self.square = QDoubleSpinBox(); self.square.setRange(1, 200); self.square.setValue(35.0); self.square.setSuffix(" mm square")
        self.marker = QDoubleSpinBox(); self.marker.setRange(1, 200); self.marker.setValue(20.0); self.marker.setSuffix(" mm marker")
        self.cols = QSpinBox(); self.cols.setRange(3, 20); self.cols.setValue(5)
        self.rows = QSpinBox(); self.rows.setRange(3, 20); self.rows.setValue(7)
        for label, widget in (("Square size", self.square), ("Marker size", self.marker), ("Board columns", self.cols), ("Board rows", self.rows)):
            right.addWidget(QLabel(label)); right.addWidget(widget)
        self.detect_button = QPushButton("Detect ChArUco")
        self.detect_button.clicked.connect(self.detect_board)
        self.capture_button = QPushButton("Capture Calibration View")
        self.capture_button.clicked.connect(self.capture_view)
        self.remove_button = QPushButton("Remove Last View")
        self.remove_button.clicked.connect(self.remove_view)
        self.calibrate_button = QPushButton("Calibrate & Save")
        self.calibrate_button.clicked.connect(self.calibrate)
        for button in (self.detect_button, self.capture_button, self.remove_button, self.calibrate_button):
            right.addWidget(button)
        self.info = QLabel("Start camera to detect the calibration board.")
        self.info.setWordWrap(True)
        right.addWidget(self.info)
        right.addStretch(1)
        root.addWidget(panel, 4)
        self.controller.frame_ready.connect(self._on_frame)

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.camera.isVisible():
            display = frame.copy()
            if self.calibrator:
                ok, corners, ids = self.calibrator.add_frame(frame)
                if ok:
                    cv2.aruco.drawDetectedCornersCharuco(display, corners, ids, (0, 255, 0))
                    self.current_corners, self.current_ids = corners, ids
            self.camera.set_frame(display)

    def detect_board(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "No camera", "Start camera first.")
            return
        self._ensure_calibrator()
        ok, corners, ids = self.calibrator.add_frame(self.latest_frame)
        if ok:
            self.current_corners, self.current_ids = corners, ids
            self.info.setText(f"Detected {len(corners)} ChArUco corners.")
        else:
            self.info.setText("No valid ChArUco board detected.")

    def _ensure_calibrator(self):
        if self.calibrator is None:
            self.calibrator = IntrinsicCalibration(
                self.square.value(), self.marker.value(),
                (self.cols.value(), self.rows.value())
            )

    def capture_view(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "No frame", "Start camera first.")
            return
        self._ensure_calibrator()
        ok, corners, ids = self.calibrator.add_frame(self.latest_frame)
        if not ok:
            self.info.setText("Cannot capture: ChArUco board not detected.")
            return
        diverse, reason = self.calibrator.check_diversity(corners, ids)
        if not diverse:
            self.info.setText(reason)
            return
        self.calibrator.commit_frame(corners, ids)
        self.current_corners, self.current_ids = corners, ids
        self.info.setText(f"Captured {len(self.calibrator.all_charuco_corners)} calibration views.")

    def remove_view(self):
        if self.calibrator and self.calibrator.all_charuco_corners:
            self.calibrator.all_charuco_corners.pop()
            self.calibrator.all_charuco_ids.pop()
            self.info.setText(f"Views: {len(self.calibrator.all_charuco_corners)}")

    def calibrate(self):
        if not self.calibrator or len(self.calibrator.all_charuco_corners) < 5:
            QMessageBox.warning(self, "Insufficient views", "Capture at least five diverse views.")
            return
        try:
            rms = self.calibrator.calibrate()
            path = self.controller.root_dir / "camera_intrinsic_calibration.json"
            self.calibrator.save_calibration(str(path))
            self.info.setText(f"Calibration saved. RMS reprojection error: {rms:.4f} px")
        except Exception as exc:
            QMessageBox.critical(self, "Calibration failed", str(exc))

    def on_activated(self):
        pass
