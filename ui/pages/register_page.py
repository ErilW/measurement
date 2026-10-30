from pathlib import Path
import json
import uuid
from datetime import datetime
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QLineEdit,
    QTableWidget, QTableWidgetItem, QMessageBox, QFileDialog, QFrame
)
from ui.widgets.camera_view import CameraView


class RegisterPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.candidates = []
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera = CameraView("REFERENCE CAPTURE")
        left.addWidget(self.camera, 1)
        actions = QHBoxLayout()
        capture = QPushButton("Capture Reference")
        capture.clicked.connect(self.capture_reference)
        load = QPushButton("Load Image")
        load.clicked.connect(self.load_image)
        detect = QPushButton("Detect Holes")
        detect.clicked.connect(self.detect_holes)
        actions.addWidget(capture)
        actions.addWidget(load)
        actions.addWidget(detect)
        left.addLayout(actions)
        root.addLayout(left, 6)

        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        title = QLabel("HOLE REGISTRATION")
        title.setObjectName("section")
        self.plate_name = QLineEdit()
        self.plate_name.setPlaceholderText("Plate name")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Candidate", "X", "Y", "Radius"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.hole_name = QLineEdit()
        self.hole_name.setPlaceholderText("Selected hole name")
        save_hole = QPushButton("Assign / Update Name")
        save_hole.clicked.connect(self.assign_name)
        save_template = QPushButton("Save Registration JSON")
        save_template.clicked.connect(self.save_registration)
        self.message = QLabel("Capture or load a reference image to begin.")
        self.message.setWordWrap(True)
        right.addWidget(title)
        right.addWidget(self.plate_name)
        right.addWidget(self.table, 1)
        right.addWidget(self.hole_name)
        right.addWidget(save_hole)
        right.addWidget(save_template)
        right.addWidget(self.message)
        root.addWidget(panel, 4)

        self.controller.frame_ready.connect(self._on_frame)

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.camera.isVisible():
            self.camera.set_frame(frame)

    def capture_reference(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "No frame", "Start the camera before capturing.")
            return
        self.reference = self.latest_frame.copy()
        self.camera.set_frame(self.reference)
        self.message.setText(f"Captured reference: {self.reference.shape[1]} × {self.reference.shape[0]}")

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load reference image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Invalid image", "Could not read selected image.")
            return
        self.reference = image
        self.camera.set_frame(image)
        self.message.setText(f"Loaded: {Path(path).name}")

    def detect_holes(self):
        if not hasattr(self, "reference"):
            QMessageBox.warning(self, "No reference", "Capture or load a reference image first.")
            return
        gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        maps = [otsu, cv2.bitwise_not(otsu)]
        found = []
        h, w = gray.shape[:2]
        min_r, max_r = 10.0, min(h, w) * 0.40
        for binary in maps:
            contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if len(contour) < 20:
                    continue
                area = cv2.contourArea(contour)
                if area < np.pi * min_r * min_r:
                    continue
                perimeter = cv2.arcLength(contour, True)
                if perimeter <= 1e-6:
                    continue
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < 0.58:
                    continue
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                if radius < min_r or radius > max_r:
                    continue
                found.append({"center": [float(cx), float(cy)], "radius": float(radius), "circularity": float(circularity)})
        found.sort(key=lambda item: (round(item["center"][1] / 40), item["center"][0]))
        kept = []
        for item in found:
            if any(np.linalg.norm(np.array(item["center"]) - np.array(other["center"])) < max(item["radius"], other["radius"]) * 0.85 for other in kept):
                continue
            kept.append(item)
        self.candidates = kept
        self.table.setRowCount(len(kept))
        for index, item in enumerate(kept):
            values = [f"C{index+1:03d}", f"{item['center'][0]:.2f}", f"{item['center'][1]:.2f}", f"{item['radius']:.2f}"]
            for col, value in enumerate(values):
                self.table.setItem(index, col, QTableWidgetItem(value))
        self.message.setText(f"{len(kept)} candidate contours detected. Select a row to assign its name.")

    def assign_name(self):
        row = self.table.currentRow()
        name = self.hole_name.text().strip()
        if row < 0 or row >= len(self.candidates):
            QMessageBox.warning(self, "Select candidate", "Select a candidate row first.")
            return
        if not name:
            QMessageBox.warning(self, "Missing name", "Enter a hole name.")
            return
        self.candidates[row]["hole_id"] = f"H{row+1:02d}"
        self.candidates[row]["name"] = name
        self.table.setItem(row, 0, QTableWidgetItem(self.candidates[row]["hole_id"]))
        self.message.setText(f"{self.candidates[row]['hole_id']} named {name}")

    def save_registration(self):
        if not hasattr(self, "reference") or not self.candidates:
            QMessageBox.warning(self, "Nothing to save", "Capture a reference and detect holes first.")
            return
        if any("hole_id" not in item for item in self.candidates):
            QMessageBox.warning(self, "Incomplete registration", "Assign a name to every detected hole first.")
            return
        registration_id = f"PLATE_{uuid.uuid4().hex[:8].upper()}"
        folder = self.controller.root_dir / "data" / "registrations" / registration_id
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "reference.png"), self.reference)
        payload = {
            "schema_version": 1,
            "registration_id": registration_id,
            "plate_name": self.plate_name.text().strip() or registration_id,
            "reference_image": "reference.png",
            "reference_resolution": [int(self.reference.shape[1]), int(self.reference.shape[0])],
            "coordinate_system": "reference_image",
            "holes": self.candidates,
            "created_at": datetime.now().isoformat()
        }
        target = folder / "registration.json"
        temp = target.with_suffix(".json.tmp")
        temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp.replace(target)
        self.message.setText(f"Saved registration: {registration_id}")

    def on_activated(self):
        pass
