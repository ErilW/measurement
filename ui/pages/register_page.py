"""
Workpiece Feature & Plate Registration Page.
Features robust Plate Silhouette Detection (detects dark plate on bright backlight)
and isolates holes exclusively inside the plate boundary, eliminating background artifacts.
"""

import json
import uuid
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from core.plate_detection import (
    find_plate_roi, detect_plate_and_holes, rectify_plate,
    detect_holes_rectified, _ordered_plate_quad,
)
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
    QLineEdit, QTableWidget, QTableWidgetItem, QMessageBox,
    QFileDialog, QFrame, QHeaderView, QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox
)
from core.image_io import load_image
from ui.widgets.camera_view import CameraView


class RegisterPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.use_file_image = False
        self.reference = None
        self.plate_contour = None
        self.candidates = []
        self.selected_index = -1
        # Canonical (rectified) registration state
        self.source_reference = None
        self.is_canonical = False
        self.canonical_size = None
        self.source_orientation_deg = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # ── Left: Interactive Reference Image Viewport ───────────
        left = QVBoxLayout()
        left.setSpacing(10)
        self.camera = CameraView("REFERENCE IMAGE & BLOB REGISTRATION")
        self.camera.image_clicked.connect(self._on_image_clicked)
        left.addWidget(self.camera, 1)

        actions = QHBoxLayout()
        actions.setSpacing(10)
        self.btn_capture = QPushButton("📸 Capture Reference")
        self.btn_capture.setObjectName("secondary")
        self.btn_capture.clicked.connect(self.capture)
        actions.addWidget(self.btn_capture)

        self.btn_load = QPushButton("📁 Load Image")
        self.btn_load.setObjectName("secondary")
        self.btn_load.clicked.connect(self.load)
        actions.addWidget(self.btn_load)

        self.btn_detect = QPushButton("🔍 Detect Blobs")
        self.btn_detect.setObjectName("primary")
        self.btn_detect.clicked.connect(self.detect)
        actions.addWidget(self.btn_detect)

        actions.addStretch(1)
        left.addLayout(actions)
        root.addLayout(left, 7)

        # ── Right: Registration & Parameters Panel ───────────────
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(16, 14, 16, 14)
        right.setSpacing(10)

        title = QLabel("PLATE FEATURE REGISTRATION")
        title.setObjectName("section")
        right.addWidget(title)

        # Plate identifier & Plate-level tolerance
        row_pid = QHBoxLayout()
        row_pid.addWidget(QLabel("Plate Name:"))
        self.plate_name_edit = QLineEdit()
        self.plate_name_edit.setPlaceholderText("e.g. Master_Plate_01")
        self.plate_name_edit.setText("PLATE_01")
        row_pid.addWidget(self.plate_name_edit, 1)

        row_pid.addWidget(QLabel("Tol (±):"))
        self.plate_tol_edit = QDoubleSpinBox()
        self.plate_tol_edit.setRange(0.0, 5.0)
        self.plate_tol_edit.setDecimals(3)
        self.plate_tol_edit.setSingleStep(0.01)
        self.plate_tol_edit.setSpecialValueText("Default")
        self.plate_tol_edit.setSuffix(" mm")
        self.plate_tol_edit.setValue(0.0)
        self.plate_tol_edit.setToolTip("0.000 = pakai Default (Preferences); isi nilai > 0 untuk toleransi khusus plate ini")
        row_pid.addWidget(self.plate_tol_edit)
        right.addLayout(row_pid)

        # Blob Detection Parameters
        self.opt_box = QFrame()
        self.opt_box.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px;")
        opt_layout = QVBoxLayout(self.opt_box)
        opt_layout.setSpacing(6)

        lbl_params = QLabel("Detection Parameters:")
        lbl_params.setStyleSheet("font-weight:700;font-size:9pt;color:#334155;")
        opt_layout.addWidget(lbl_params)

        self.chk_restrict_plate = QCheckBox("Isolate to Dark Plate Only (Backlit Mode)")
        self.chk_restrict_plate.setChecked(True)
        self.chk_restrict_plate.setStyleSheet("font-weight:600;color:#1D4ED8;")
        opt_layout.addWidget(self.chk_restrict_plate)

        row_pol = QHBoxLayout()
        row_pol.addWidget(QLabel("Polarity:"))
        self.combo_polarity = QComboBox()
        self.combo_polarity.addItems([
            "Bright Backlit (White Holes)",
            "Dark Toplit (Black Holes)",
            "Auto (Both Bright & Dark)",
        ])
        row_pol.addWidget(self.combo_polarity, 1)
        opt_layout.addLayout(row_pol)

        row_area = QHBoxLayout()
        row_area.addWidget(QLabel("Min Area:"))
        self.spin_min_area = QSpinBox()
        self.spin_min_area.setRange(5, 500000)
        self.spin_min_area.setValue(30)
        self.spin_min_area.setSuffix(" px")
        row_area.addWidget(self.spin_min_area)

        row_area.addWidget(QLabel("Max Area:"))
        self.spin_max_area = QSpinBox()
        self.spin_max_area.setRange(200, 20000000)
        self.spin_max_area.setValue(2000000)
        self.spin_max_area.setSuffix(" px")
        row_area.addWidget(self.spin_max_area)
        opt_layout.addLayout(row_area)

        right.addWidget(self.opt_box)

        # Detected Blobs Table
        lbl_tbl = QLabel("Detected Holes / Workpiece Features:")
        lbl_tbl.setStyleSheet("font-weight:700;font-size:9pt;color:#334155;")
        right.addWidget(lbl_tbl)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "Name", "Nominal mm", "Tol (± mm)", "Center (X, Y)", "Diameter px"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        right.addWidget(self.table, 1)

        # Hole Editing / Renaming Box
        edit_box = QFrame()
        edit_box.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px;")
        edit_layout = QVBoxLayout(edit_box)
        edit_layout.setSpacing(6)

        row_name = QHBoxLayout()
        row_name.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Selected hole name")
        row_name.addWidget(self.name_edit, 1)

        row_name.addWidget(QLabel("Nominal:"))
        self.nominal_edit = QDoubleSpinBox()
        self.nominal_edit.setRange(0.01, 500.0)
        self.nominal_edit.setDecimals(3)
        self.nominal_edit.setValue(10.0)
        self.nominal_edit.setSuffix(" mm")
        row_name.addWidget(self.nominal_edit)

        row_name.addWidget(QLabel("Tol:"))
        self.hole_tol_edit = QDoubleSpinBox()
        self.hole_tol_edit.setRange(0.0, 5.0)
        self.hole_tol_edit.setDecimals(3)
        self.hole_tol_edit.setSingleStep(0.01)
        self.hole_tol_edit.setSpecialValueText("Default")
        self.hole_tol_edit.setSuffix(" mm")
        self.hole_tol_edit.setValue(0.0)
        self.hole_tol_edit.setToolTip("0.000 = ikut toleransi Plate/Default; isi nilai > 0 untuk toleransi khusus lubang ini")
        row_name.addWidget(self.hole_tol_edit)

        btn_assign = QPushButton("Update")
        btn_assign.setObjectName("secondary")
        btn_assign.clicked.connect(self.assign)
        row_name.addWidget(btn_assign)
        edit_layout.addLayout(row_name)

        btn_row = QHBoxLayout()
        btn_delete = QPushButton("🗑 Delete Selected")
        btn_delete.setObjectName("secondary")
        btn_delete.clicked.connect(self.delete_selected)
        btn_row.addWidget(btn_delete)

        btn_clear = QPushButton("🧹 Clear All")
        btn_clear.setObjectName("secondary")
        btn_clear.clicked.connect(self.clear_all)
        btn_row.addWidget(btn_clear)
        edit_layout.addLayout(btn_row)

        right.addWidget(edit_box)

        # Save Registration Button
        self.btn_save = QPushButton("💾 Save Registration JSON")
        self.btn_save.setObjectName("primary")
        self.btn_save.clicked.connect(self.save)
        right.addWidget(self.btn_save)

        # Status & feedback label
        self.info_lbl = QLabel("Capture or load a reference image, then click 'Detect Blobs'. Click any blob on image to select it.")
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setObjectName("muted")
        right.addWidget(self.info_lbl)

        root.addWidget(panel, 3)

        # Frame listener
        controller.frame_ready.connect(self._on_frame)
        controller.ui_mode_changed.connect(self._apply_ui_mode)
        self._apply_ui_mode(controller.ui_mode)

    def _apply_ui_mode(self, mode: str):
        self.opt_box.setVisible(mode == "research")

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if not self.use_file_image and self.isVisible() and self.reference is None:
            self.camera.set_frame(frame)

    def _set_reference_image(self, image: np.ndarray, status_text: str):
        self.reference = image
        self.plate_contour = None
        self.candidates = []
        self.selected_index = -1
        self.source_reference = None
        self.is_canonical = False
        self.canonical_size = None
        self.source_orientation_deg = None
        self.table.setRowCount(0)
        self.camera.set_frame(image)
        self.info_lbl.setText(status_text)

    def capture(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "No Camera Frame", "Start the camera first.")
            return
        self.use_file_image = False
        frame = self.latest_frame.copy()
        h, w = frame.shape[:2]
        self._set_reference_image(frame, f"✓ Captured reference frame ({w}×{h} px). Click 'Detect Blobs'.")

    def load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Reference Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.dng *.cr2 *.nef *.arw)"
        )
        if not path:
            return
        image = load_image(path)
        if image is None:
            QMessageBox.warning(self, "Image Error", "Cannot read image file.")
            return
        self.use_file_image = True
        h, w = image.shape[:2]
        self._set_reference_image(image, f"✓ Loaded {Path(path).name} ({w}×{h} px). Click 'Detect Blobs'.")

    def accept_tree_image(self, image, path: str):
        self.use_file_image = True
        h, w = image.shape[:2]
        self._set_reference_image(image, f"✓ Loaded {Path(path).name} ({w}×{h} px). Click 'Detect Blobs'.")
        panel = getattr(self.controller, "image_panel", None)
        if panel is not None:
            panel.set_status(f"Sumber: file {Path(path).name} ({w}x{h})")

    def accept_camera_mode(self):
        self.use_file_image = False
        self.reference = None
        panel = getattr(self.controller, "image_panel", None)
        if panel is not None:
            panel.set_status("Sumber: kamera")
        if self.latest_frame is not None:
            self.camera.set_frame(self.latest_frame)
            self.info_lbl.setText("Mode kamera aktif. Klik 'Capture Reference' untuk mengambil gambar.")

    def _find_plate_roi(self, gray: np.ndarray):
        return find_plate_roi(gray)

    def detect(self):
        if self.reference is None:
            QMessageBox.warning(self, "No Image", "Capture or load an image first.")
            return
        # Re-detect always starts from the untouched source photo.
        if self.source_reference is not None:
            self.reference = self.source_reference
            self.is_canonical = False
            self.canonical_size = None
            self.source_orientation_deg = None

        min_area = float(self.spin_min_area.value())
        max_area = float(self.spin_max_area.value())
        restrict_to_plate = self.chk_restrict_plate.isChecked()

        if restrict_to_plate:
            result = detect_plate_and_holes(self.reference, min_area, max_area)
            if result["plate_contour"] is not None:
                # Canonical flow: read the plate orientation from its
                # top edge, rotate the plate to 0 degrees (rectify),
                # and register every hole in that straightened frame.
                quad = _ordered_plate_quad(result["plate_contour"])
                edge = quad[1] - quad[0]
                angle = float(np.degrees(np.arctan2(edge[1], edge[0])))
                rectified, _M, size = rectify_plate(
                    self.reference, result["plate_contour"]
                )
                if rectified is None:
                    self.info_lbl.setText("Rectification failed for the detected plate.")
                    return
                self.source_reference = self.reference
                self.reference = rectified
                self.is_canonical = True
                self.canonical_size = size
                self.source_orientation_deg = angle
                self.plate_contour = None
                detected_candidates = detect_holes_rectified(
                    rectified, min_area, max_area
                )
                self._canonical_note = (
                    f"Orientasi plat {angle:+.1f}°, diputar ke 0° "
                    f"(frame kanonik {size[0]}x{size[1]}). "
                )
            elif result["holes"]:
                # Plate outline not isolable, but holes were found over
                # the full frame: register them as-is, without a
                # canonical frame.
                self.plate_contour = None
                self.is_canonical = False
                self._canonical_note = (
                    "Plat tidak terisolasi; lubang dari deteksi full-frame. "
                )
                detected_candidates = result["holes"]
            else:
                self.info_lbl.setText(
                    f"{result['error']} "
                    "Disable plate restriction only if full-frame detection is intended."
                )
                self.candidates = []
                self._populate_table()
                self._update_overlay()
                return
        else:
            # Preserve the existing unrestricted SimpleBlobDetector behavior.
            gray = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
            mode = self.combo_polarity.currentIndex()
            colors = [255] if mode == 0 else ([0] if mode == 1 else [255, 0])
            all_kps = []
            for blob_color in colors:
                params = cv2.SimpleBlobDetector_Params()
                params.minThreshold = 15
                params.maxThreshold = 235
                params.thresholdStep = 10
                params.filterByArea = True
                params.minArea = min_area
                params.maxArea = max_area
                params.filterByCircularity = False
                params.filterByConvexity = False
                params.filterByInertia = False
                params.filterByColor = True
                params.blobColor = blob_color
                params.minDistBetweenBlobs = 10.0
                all_kps.extend(cv2.SimpleBlobDetector_create(params).detect(gray))

            unique_kps = []
            for kp in all_kps:
                if not any(np.hypot(kp.pt[0] - u.pt[0], kp.pt[1] - u.pt[1]) < 10.0
                           for u in unique_kps):
                    unique_kps.append(kp)
            detected_candidates = []
            for kp in unique_kps:
                radius = float(kp.size / 2.0)
                detected_candidates.append({
                    "center": [float(kp.pt[0]), float(kp.pt[1])],
                    "size": float(kp.size), "radius": radius,
                    "area": float(np.pi * radius * radius), "contour": None,
                })

        for item in detected_candidates:
            item["nominal_mm"] = 10.0
        detected_candidates.sort(
            key=lambda item: (round(item["center"][1] / 60.0), item["center"][0])
        )
        for idx, item in enumerate(detected_candidates):
            item["hole_id"] = f"H{idx + 1:02d}"
            item["name"] = f"Hole_{idx + 1}"

        self.candidates = detected_candidates
        self._populate_table()
        self.selected_index = 0 if self.candidates else -1
        self._update_overlay()
        note = getattr(self, "_canonical_note", "")
        self.info_lbl.setText(
            f"{note}Detected {len(self.candidates)} holes. "
            "Set each hole's nominal, then Save Registration."
        )

    def _populate_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.candidates))
        for index, item in enumerate(self.candidates):
            hid = item.get("hole_id", f"H{index+1:02d}")
            name = item.get("name", hid)
            nom = item.get("nominal_mm", 10.0)
            htol = item.get("tolerance_mm")
            tol_str = f"{htol:.3f}" if (htol is not None and htol > 0) else "Default"
            cx, cy = item["center"]
            size = item["size"]

            self.table.setItem(index, 0, QTableWidgetItem(hid))
            self.table.setItem(index, 1, QTableWidgetItem(name))
            self.table.setItem(index, 2, QTableWidgetItem(f"{nom:.3f}"))
            self.table.setItem(index, 3, QTableWidgetItem(tol_str))
            self.table.setItem(index, 4, QTableWidgetItem(f"({cx:.1f}, {cy:.1f})"))
            self.table.setItem(index, 5, QTableWidgetItem(f"{size:.1f}"))
        self.table.blockSignals(False)

    def _update_overlay(self):
        if self.reference is None:
            return
        overlay = self.reference.copy()

        # Canonical frame: the rectified plate fills the whole image.
        if self.is_canonical:
            hh, ww = overlay.shape[:2]
            cv2.rectangle(overlay, (1, 1), (ww - 2, hh - 2), (255, 200, 0), 3)
            cv2.putText(overlay, "[ Canonical Frame - 0 deg ]", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)

        # Draw plate boundary contour if detected (Cyan outline)
        if self.plate_contour is not None and self.chk_restrict_plate.isChecked():
            cv2.drawContours(overlay, [self.plate_contour], -1, (255, 200, 0), 2)
            # Label plate boundary
            x, y, _w, _h = cv2.boundingRect(self.plate_contour)
            cv2.putText(overlay, "[ Plate Silhouette Boundary ]", (x + 5, max(25, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)

        for index, item in enumerate(self.candidates):
            cx, cy = int(round(item["center"][0])), int(round(item["center"][1]))
            radius = max(3, int(round(item["radius"])))
            is_selected = (index == self.selected_index)
            cnt = item.get("contour")

            if is_selected:
                color = (0, 255, 255)  # Cyan/Yellow
                if cnt is not None:
                    cv2.drawContours(overlay, [cnt], -1, color, 3)
                cv2.circle(overlay, (cx, cy), radius + 4, color, 2)
                cv2.circle(overlay, (cx, cy), radius, color, 2)
                cv2.line(overlay, (cx - 12, cy), (cx + 12, cy), color, 2)
                cv2.line(overlay, (cx, cy - 12), (cx, cy + 12), color, 2)
            else:
                color = (0, 220, 90)  # Green
                if cnt is not None:
                    cv2.drawContours(overlay, [cnt], -1, color, 2)
                cv2.circle(overlay, (cx, cy), radius, color, 2)
                cv2.circle(overlay, (cx, cy), 3, color, -1)

            label = item.get('name', item.get('hole_id'))
            cv2.putText(overlay, label, (cx + radius + 6, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 2)

        self.camera.set_frame(overlay)

    def _on_image_clicked(self, x, y):
        if not self.candidates:
            return
        min_dist = float("inf")
        best_idx = -1
        for idx, item in enumerate(self.candidates):
            cx, cy = item["center"]
            dist = np.hypot(x - cx, y - cy)
            radius = item["radius"]
            cnt = item.get("contour")
            inside = (cnt is not None and cv2.pointPolygonTest(cnt, (x, y), False) >= 0)
            if inside or dist <= max(radius * 1.3, 25.0):
                if dist < min_dist:
                    min_dist = dist
                    best_idx = idx

        if best_idx >= 0:
            self.selected_index = best_idx
            self.table.selectRow(best_idx)
            cand = self.candidates[best_idx]
            self.name_edit.setText(cand.get("name", cand.get("hole_id")))
            self.nominal_edit.setValue(cand.get("nominal_mm", 10.0))
            self.hole_tol_edit.setValue(float(cand.get("tolerance_mm") or 0.0))
            self._update_overlay()
            self.info_lbl.setText(f"Selected: {cand.get('name')} at ({cand['center'][0]:.1f}, {cand['center'][1]:.1f}) px.")

    def _on_table_selection_changed(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            row = rows[0].row()
            if 0 <= row < len(self.candidates):
                self.selected_index = row
                cand = self.candidates[row]
                self.name_edit.setText(cand.get("name", cand.get("hole_id")))
                self.nominal_edit.setValue(cand.get("nominal_mm", 10.0))
                self.hole_tol_edit.setValue(float(cand.get("tolerance_mm") or 0.0))
                self._update_overlay()

    def assign(self):
        if self.selected_index < 0 or self.selected_index >= len(self.candidates):
            QMessageBox.warning(self, "Select Hole", "Click on a hole or select a row in the table first.")
            return
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Name Required", "Enter a name for the selected hole.")
            return
        nom = self.nominal_edit.value()
        htol = self.hole_tol_edit.value()
        self.candidates[self.selected_index]["name"] = name
        self.candidates[self.selected_index]["nominal_mm"] = nom
        if htol > 0:
            self.candidates[self.selected_index]["tolerance_mm"] = round(float(htol), 4)
        else:
            self.candidates[self.selected_index].pop("tolerance_mm", None)
        self.table.setItem(self.selected_index, 1, QTableWidgetItem(name))
        self.table.setItem(self.selected_index, 2, QTableWidgetItem(f"{nom:.3f}"))
        self.table.setItem(self.selected_index, 3, QTableWidgetItem(f"{htol:.3f}" if htol > 0 else "Default"))
        self._update_overlay()
        tol_info = f", tol ±{htol:.3f} mm" if htol > 0 else ", tol Default"
        self.info_lbl.setText(f"✓ Updated hole: '{name}', nominal {nom:.3f} mm{tol_info}.")

    def delete_selected(self):
        if self.selected_index < 0 or self.selected_index >= len(self.candidates):
            return
        del self.candidates[self.selected_index]
        self._populate_table()
        self.selected_index = min(self.selected_index, len(self.candidates) - 1)
        self._update_overlay()

    def clear_all(self):
        self.candidates.clear()
        self.selected_index = -1
        self.table.setRowCount(0)
        self._update_overlay()
        self.info_lbl.setText("All registered features cleared.")

    def save(self):
        if self.reference is None or not self.candidates:
            QMessageBox.warning(self, "No Registration", "Detect holes first.")
            return

        plate_name = self.plate_name_edit.text().strip() or "PLATE_DEFAULT"
        reg_id = f"PLATE_{uuid.uuid4().hex[:8].upper()}"
        folder = self.controller.root_dir / "data" / "registrations" / reg_id
        folder.mkdir(parents=True, exist_ok=True)

        ref_path = folder / "reference.png"
        cv2.imwrite(str(ref_path), self.reference)

        serializable_holes = []
        for cand in self.candidates:
            cnt_pts = []
            if cand.get("contour") is not None:
                pts = cand["contour"].reshape(-1, 2).tolist()
                step = max(1, len(pts) // 150)
                cnt_pts = pts[::step]

            hole_entry = {
                "hole_id": cand["hole_id"],
                "name": cand.get("name", cand["hole_id"]),
                "nominal_mm": cand.get("nominal_mm", 10.0),
                "center": cand["center"],
                "size": cand["size"],
                "radius": cand["radius"],
                "area": cand["area"],
                "contour_polygon": cnt_pts,
            }
            if cand.get("tolerance_mm") and float(cand["tolerance_mm"]) > 0:
                hole_entry["tolerance_mm"] = float(cand["tolerance_mm"])
            serializable_holes.append(hole_entry)

        plate_contour_pts = []
        if self.is_canonical and self.canonical_size is not None:
            W, H = self.canonical_size
            plate_contour_pts = [[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]
        elif self.plate_contour is not None:
            pts = self.plate_contour.reshape(-1, 2).tolist()
            step = max(1, len(pts) // 200)
            plate_contour_pts = pts[::step]

        payload = {
            "schema_version": 4,
            "registration_id": reg_id,
            "plate_name": plate_name,
            "reference_image": "reference.png",
            "reference_resolution": [self.reference.shape[1], self.reference.shape[0]],
            "canonical": bool(self.is_canonical),
            "canonical_size": list(self.canonical_size) if self.canonical_size else None,
            "source_orientation_deg": self.source_orientation_deg,
            "plate_boundary_polygon": plate_contour_pts,
            "detection_parameters": {
                "restrict_to_plate": self.chk_restrict_plate.isChecked(),
                "min_area": float(self.spin_min_area.value()),
                "max_area": float(self.spin_max_area.value()),
                "plate_threshold": 90,
                "hole_thresholds": [90, 128, 150],
                "deduplication_distance_px": 8.0,
            },
            "holes": serializable_holes,
            "created_at": datetime.now().isoformat(),
        }

        if self.plate_tol_edit.value() > 0:
            payload["tolerance_mm"] = round(float(self.plate_tol_edit.value()), 4)

        target = folder / "registration.json"
        target.write_text(self.controller.format_registration_json(payload), encoding="utf-8")

        self.controller.set_active_registration(payload, target)

        msg = f"✓ Saved registration '{plate_name}' ({len(self.candidates)} holes) to:\n{target}"
        self.info_lbl.setText(msg)
        QMessageBox.information(self, "Registration Saved", msg)

    def on_activated(self):
        pass
