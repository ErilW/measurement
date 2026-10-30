from pathlib import Path
import json
import uuid
from datetime import datetime
import cv2
import numpy as np
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QLineEdit, QTableWidget, QTableWidgetItem, QMessageBox, QFileDialog, QFrame
from ui.widgets.camera_view import CameraView

class RegisterPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.reference = None
        self.candidates = []
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.camera = CameraView("REFERENCE IMAGE")
        left.addWidget(self.camera, 1)
        actions = QHBoxLayout()
        for label, callback in (("Capture Reference", self.capture), ("Load Image", self.load), ("Detect Holes", self.detect)):
            button = QPushButton(label)
            button.clicked.connect(callback)
            actions.addWidget(button)
        left.addLayout(actions)
        root.addLayout(left, 6)
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        title = QLabel("HOLE REGISTRATION")
        title.setObjectName("section")
        self.plate = QLineEdit()
        self.plate.setPlaceholderText("Plate name")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Candidate / ID", "X px", "Y px", "Radius"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Selected hole name")
        assign = QPushButton("Assign Name")
        assign.clicked.connect(self.assign)
        save = QPushButton("Save Registration JSON")
        save.clicked.connect(self.save)
        self.info = QLabel("Capture or load reference image.")
        self.info.setWordWrap(True)
        for widget in (title, self.plate, self.table, self.name, assign, save, self.info):
            right.addWidget(widget)
        root.addWidget(panel, 4)
        controller.frame_ready.connect(self._on_frame)

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.camera.isVisible() and self.reference is None:
            self.camera.set_frame(frame)

    def capture(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "No frame", "Start camera first.")
            return
        self.reference = self.latest_frame.copy()
        self.camera.set_frame(self.reference)
        self.info.setText(f"Captured {self.reference.shape[1]} x {self.reference.shape[0]}.")

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load reference", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Image error", "Cannot read image.")
            return
        self.reference = image
        self.camera.set_frame(image)
        self.info.setText(Path(path).name)

    def detect(self):
        if self.reference is None:
            QMessageBox.warning(self, "No image", "Capture or load an image first.")
            return
        gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        found = []
        h, w = gray.shape[:2]
        for binary in (otsu, cv2.bitwise_not(otsu)):
            contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if len(contour) < 20:
                    continue
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if area < np.pi * 100 or perimeter <= 1e-6:
                    continue
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                if circularity < 0.58:
                    continue
                (cx, cy), radius = cv2.minEnclosingCircle(contour)
                if radius < 10 or radius > min(h, w) * 0.4:
                    continue
                found.append({"center": [float(cx), float(cy)], "radius": float(radius), "circularity": float(circularity)})
        found.sort(key=lambda item: (round(item["center"][1] / 40), item["center"][0]))
        self.candidates = []
        for item in found:
            center = np.asarray(item["center"])
            if any(np.linalg.norm(center - np.asarray(other["center"])) < max(item["radius"], other["radius"]) * 0.85 for other in self.candidates):
                continue
            self.candidates.append(item)
        self.table.setRowCount(len(self.candidates))
        overlay = self.reference.copy()
        for index, item in enumerate(self.candidates):
            x, y = map(int, item["center"])
            radius = int(item["radius"])
            values = [f"C{index+1:03d}", f"{x:.2f}", f"{y:.2f}", f"{radius:.2f}"]
            for col, value in enumerate(values):
                self.table.setItem(index, col, QTableWidgetItem(value))
            cv2.circle(overlay, (x, y), radius, (0, 210, 90), 2)
            cv2.putText(overlay, values[0], (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 210, 90), 2)
        self.camera.set_frame(overlay)
        self.info.setText(f"{len(self.candidates)} candidate contours detected.")

    def assign(self):
        row = self.table.currentRow()
        name = self.name.text().strip()
        if row < 0 or row >= len(self.candidates):
            QMessageBox.warning(self, "Select hole", "Select a row.")
            return
        if not name:
            QMessageBox.warning(self, "Name required", "Enter a name.")
            return
        self.candidates[row]["hole_id"] = f"H{row+1:02d}"
        self.candidates[row]["name"] = name
        self.table.setItem(row, 0, QTableWidgetItem(self.candidates[row]["hole_id"]))

    def save(self):
        if self.reference is None or not self.candidates:
            QMessageBox.warning(self, "No registration", "Detect holes first.")
            return
        if any("hole_id" not in hole for hole in self.candidates):
            QMessageBox.warning(self, "Incomplete", "Assign a name to every hole.")
            return
        registration_id = f"PLATE_{uuid.uuid4().hex[:8].upper()}"
        folder = self.controller.root_dir / "data" / "registrations" / registration_id
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "reference.png"), self.reference)
        payload = {
            "schema_version": 1,
            "registration_id": registration_id,
            "plate_name": self.plate.text().strip() or registration_id,
            "reference_image": "reference.png",
            "reference_resolution": [self.reference.shape[1], self.reference.shape[0]],
            "coordinate_system": "reference_image",
            "holes": self.candidates,
            "created_at": datetime.now().isoformat()
        }
        target = folder / "registration.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(target)
        self.info.setText(f"Saved registration {registration_id}.")

    def on_activated(self):
        pass
