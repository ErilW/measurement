"""
Live Inspection Page.
Prominent INSPECT button, SR model selector (RAW, Bicubic, EDSR, SwinIR, HAN, NLSN, Real-ESRGAN),
real-time hole metrology, automatic run storage (JSON + CSV),
and comparison history view filterable across models and resolutions.
"""

from pathlib import Path
from datetime import datetime
import json
import uuid

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
    QFrame, QTableWidget, QTableWidgetItem, QFileDialog, QHeaderView,
    QComboBox, QDoubleSpinBox, QMessageBox, QTabWidget, QSplitter
)

from ui.widgets.camera_view import CameraView
from ui.widgets.model_upload_dialog import ModelUploadDialog
from object_measurement import ObjectMeasurement
from core.storage import HoleMeasurement, MeasurementRun


class LivePage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.current_registration = None
        self.last_annotated_frame = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # ── Left: Camera Viewport & Inspection Control Bar ───────
        left = QVBoxLayout()
        left.setSpacing(10)

        self.camera = CameraView("LIVE CAMERA INSPECTION")
        left.addWidget(self.camera, 1)

        # Inspection Command Bar
        cmd_bar = QHBoxLayout()
        cmd_bar.setSpacing(12)

        self.btn_inspect = QPushButton("⚡ INSPECT CURRENT FRAME")
        self.btn_inspect.setObjectName("primary")
        self.btn_inspect.setStyleSheet(
            "QPushButton#primary { font-size: 11pt; font-weight: 800; padding: 12px 28px; background: #1D4ED8; }"
            "QPushButton#primary:hover { background: #1E40AF; }"
        )
        self.btn_inspect.clicked.connect(self.inspect_current_frame)
        cmd_bar.addWidget(self.btn_inspect)

        cmd_bar.addWidget(QLabel("Tolerance:"))
        self.spin_tolerance = QDoubleSpinBox()
        self.spin_tolerance.setRange(0.001, 5.0)
        self.spin_tolerance.setDecimals(3)
        self.spin_tolerance.setValue(0.050)
        self.spin_tolerance.setSuffix(" mm")
        self.spin_tolerance.valueChanged.connect(self._update_live_telemetry_bar)
        cmd_bar.addWidget(self.spin_tolerance)

        self.lbl_stats_summary = QLabel("Run Stats: No run yet")
        self.lbl_stats_summary.setStyleSheet("font-weight:700;color:#1E293B;background:#F1F5F9;padding:6px 14px;border-radius:6px;")
        cmd_bar.addWidget(self.lbl_stats_summary, 1)

        left.addLayout(cmd_bar)

        # ── Persistent Live Telemetry & System Status Footer Bar ──
        telemetry_frame = QFrame()
        telemetry_frame.setStyleSheet(
            "background: #0F172A; color: #FFFFFF; border-radius: 8px; padding: 8px 12px;"
        )
        tele_layout = QHBoxLayout(telemetry_frame)
        tele_layout.setContentsMargins(10, 6, 10, 6)
        tele_layout.setSpacing(16)

        self.lbl_tele_plate = QLabel("Plate: None")
        self.lbl_tele_plate.setStyleSheet("font-weight:700; color: #38BDF8; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_plate)

        self.lbl_tele_model = QLabel("SR Model: RAW")
        self.lbl_tele_model.setStyleSheet("font-weight:700; color: #4ADE80; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_model)

        self.lbl_tele_calib = QLabel("Calibration: No Profile")
        self.lbl_tele_calib.setStyleSheet("font-weight:700; color: #FBBF24; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_calib)

        self.lbl_tele_tol = QLabel("Tol: ±0.050 mm")
        self.lbl_tele_tol.setStyleSheet("font-weight:700; color: #E2E8F0; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_tol)

        tele_layout.addStretch(1)

        self.lbl_tele_holes = QLabel("Holes: 0 registered")
        self.lbl_tele_holes.setStyleSheet("color: #94A3B8; font-size:9pt;")
        tele_layout.addWidget(self.lbl_tele_holes)

        left.addWidget(telemetry_frame)
        root.addLayout(left, 7)

        # ── Right: Metrology Controls, Model Selector, Results ──
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(16, 14, 16, 14)
        right.setSpacing(10)

        # 1. Model Selector Box (Always visible at top of right panel)
        model_box = QFrame()
        model_box.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px;")
        mb_layout = QVBoxLayout(model_box)
        mb_layout.setSpacing(6)

        lbl_m = QLabel("SUPER-RESOLUTION MODEL")
        lbl_m.setStyleSheet("font-weight:800;font-size:9pt;color:#0F172A;")
        mb_layout.addWidget(lbl_m)

        row_m = QHBoxLayout()
        self.combo_model = QComboBox()
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        row_m.addWidget(self.combo_model, 1)

        self.btn_manage_models = QPushButton("📂 Upload / Models")
        self.btn_manage_models.setObjectName("secondary")
        self.btn_manage_models.clicked.connect(self._open_model_dialog)
        row_m.addWidget(self.btn_manage_models)
        mb_layout.addLayout(row_m)

        row_meta = QHBoxLayout()
        row_meta.addWidget(QLabel("Height Profile:"))
        self.combo_height = QComboBox()
        self.combo_height.currentIndexChanged.connect(self._on_height_changed)
        row_meta.addWidget(self.combo_height, 1)

        row_meta.addWidget(QLabel("Active Res:"))
        self.lbl_active_res = QLabel("3840×2160")
        self.lbl_active_res.setStyleSheet("font-weight:700;color:#1D4ED8;")
        row_meta.addWidget(self.lbl_active_res)
        mb_layout.addLayout(row_meta)

        right.addWidget(model_box)

        # 2. Plate Registration Selector
        reg_bar = QHBoxLayout()
        self.btn_load_reg = QPushButton("📁 Load Registration JSON")
        self.btn_load_reg.setObjectName("secondary")
        self.btn_load_reg.clicked.connect(self._load_registration)
        reg_bar.addWidget(self.btn_load_reg)

        self.lbl_plate_status = QLabel("No plate loaded")
        self.lbl_plate_status.setStyleSheet("font-weight:700;color:#334155;")
        reg_bar.addWidget(self.lbl_plate_status, 1)
        right.addLayout(reg_bar)

        # 3. Two Tabs: Current Inspection vs Results & Comparison History
        self.tab_results = QTabWidget()

        # Tab A: Current Inspection Results
        tab_live = QWidget()
        tl_layout = QVBoxLayout(tab_live)
        tl_layout.setContentsMargins(4, 8, 4, 4)

        self.table_live = QTableWidget(0, 8)
        self.table_live.setHorizontalHeaderLabels([
            "Hole ID", "Nominal mm", "Measured mm", "Delta mm", "Model", "Resolution", "Height", "Status"
        ])
        self.table_live.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_live.horizontalHeader().setStretchLastSection(True)
        tl_layout.addWidget(self.table_live)
        self.tab_results.addTab(tab_live, "Current Run")

        # Tab B: Results & Comparison History
        tab_history = QWidget()
        th_layout = QVBoxLayout(tab_history)
        th_layout.setContentsMargins(4, 8, 4, 4)
        th_layout.setSpacing(6)

        # Filter bar
        filter_card = QFrame()
        filter_card.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:6px;")
        fc_layout = QVBoxLayout(filter_card)
        fc_layout.setSpacing(4)

        f_row1 = QHBoxLayout()
        f_row1.addWidget(QLabel("Filter Plate:"))
        self.combo_f_plate = QComboBox()
        self.combo_f_plate.currentIndexChanged.connect(self._apply_history_filters)
        f_row1.addWidget(self.combo_f_plate, 1)

        f_row1.addWidget(QLabel("Filter Model:"))
        self.combo_f_model = QComboBox()
        self.combo_f_model.currentIndexChanged.connect(self._apply_history_filters)
        f_row1.addWidget(self.combo_f_model, 1)
        fc_layout.addLayout(f_row1)

        f_row2 = QHBoxLayout()
        f_row2.addWidget(QLabel("Filter Res:"))
        self.combo_f_res = QComboBox()
        self.combo_f_res.currentIndexChanged.connect(self._apply_history_filters)
        f_row2.addWidget(self.combo_f_res, 1)

        f_row2.addWidget(QLabel("Filter Hole:"))
        self.combo_f_hole = QComboBox()
        self.combo_f_hole.currentIndexChanged.connect(self._apply_history_filters)
        f_row2.addWidget(self.combo_f_hole, 1)
        fc_layout.addLayout(f_row2)

        th_layout.addWidget(filter_card)

        # Filtered Table
        self.table_history = QTableWidget(0, 9)
        self.table_history.setHorizontalHeaderLabels([
            "Timestamp", "Plate", "Hole ID", "Nominal mm", "Measured mm", "Delta mm", "Model", "Resolution", "Status"
        ])
        self.table_history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_history.horizontalHeader().setStretchLastSection(True)
        th_layout.addWidget(self.table_history, 1)

        # History summary & export button
        hist_bot = QHBoxLayout()
        self.lbl_hist_stats = QLabel("Filtered: 0 records")
        self.lbl_hist_stats.setStyleSheet("font-size:8.5pt;font-weight:700;color:#475569;")
        hist_bot.addWidget(self.lbl_hist_stats, 1)

        self.btn_export_csv = QPushButton("📥 Export Filtered CSV")
        self.btn_export_csv.setObjectName("primary")
        self.btn_export_csv.clicked.connect(self._export_filtered_csv)
        hist_bot.addWidget(self.btn_export_csv)
        th_layout.addLayout(hist_bot)

        self.tab_results.addTab(tab_history, "Comparison History")
        right.addWidget(self.tab_results, 1)

        root.addWidget(panel, 3)

        # Frame listener
        controller.frame_ready.connect(self._on_frame)

        # Initial populate
        self._refresh_models_list()
        self._refresh_height_profiles()

    def _refresh_models_list(self):
        curr = self.combo_model.currentText()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        models = self.controller.sr.get_all_model_names()
        self.combo_model.addItems(models)
        idx = self.combo_model.findText(curr)
        self.combo_model.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_model.blockSignals(False)

    def _refresh_height_profiles(self):
        self.combo_height.blockSignals(True)
        self.combo_height.clear()
        profiles = self.controller.calibration.list_profiles()
        heights = sorted(list(set(p.height_label for p in profiles)))
        if not heights:
            heights = ["25cm", "30cm", "default"]
        self.combo_height.addItems(heights)
        self.combo_height.blockSignals(False)
        self._update_active_calibration()

    def _update_active_calibration(self):
        w = int(self.controller.camera_config.get("resolution_w", 3840))
        h = int(self.controller.camera_config.get("resolution_h", 2160))
        self.lbl_active_res.setText(f"{w}×{h}")
        ht = self.combo_height.currentText()

        # Find matching profile
        prof = self.controller.calibration.find_profile(ht, w, h)
        self.controller.set_active_profile(prof)
        self._update_live_telemetry_bar()

    def _on_model_changed(self):
        self._update_live_telemetry_bar()

    def _on_height_changed(self):
        self._update_active_calibration()

    def _update_live_telemetry_bar(self):
        # 1. Plate info
        if self.current_registration:
            pname = self.current_registration.get("plate_name", "PLATE")
            holes_count = len(self.current_registration.get("holes", []))
            self.lbl_tele_plate.setText(f"Plate: {pname}")
            self.lbl_tele_holes.setText(f"Holes: {holes_count} registered")
        else:
            self.lbl_tele_plate.setText("Plate: None loaded")
            self.lbl_tele_holes.setText("Holes: 0 registered")

        # 2. Model info
        model_name = self.combo_model.currentText() or "RAW"
        self.lbl_tele_model.setText(f"SR Model: {model_name}")

        # 3. Calibration profile & scale
        prof = self.controller.active_profile
        w = int(self.controller.camera_config.get("resolution_w", 3840))
        h = int(self.controller.camera_config.get("resolution_h", 2160))
        ht = self.combo_height.currentText() or "25cm"
        if prof and prof.H is not None:
            scale_str = f"{prof.scale_mm_per_px:.4f} mm/px"
            self.lbl_tele_calib.setText(f"Calib: {prof.height_label} @ {w}×{h} ({scale_str})")
            self.lbl_tele_calib.setStyleSheet("font-weight:700; color: #4ADE80; font-size:9.5pt;")
        else:
            self.lbl_tele_calib.setText(f"Calib: Uncalibrated for {ht} @ {w}×{h}")
            self.lbl_tele_calib.setStyleSheet("font-weight:700; color: #F87171; font-size:9.5pt;")

        # 4. Tolerance
        tol = self.spin_tolerance.value()
        self.lbl_tele_tol.setText(f"Tol: ±{tol:.3f} mm")

    def _open_model_dialog(self):
        dialog = ModelUploadDialog(self.controller.sr, parent=self)
        dialog.model_updated.connect(self._refresh_models_list)
        dialog.exec()

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.isVisible() and self.last_annotated_frame is None:
            self.camera.set_frame(frame)

    def _load_registration(self):
        reg_dir = self.controller.root_dir / "data" / "registrations"
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Registration Profile", str(reg_dir), "Registration (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.current_registration = data
            pname = data.get("plate_name", Path(path).stem)
            holes = data.get("holes", [])
            self.lbl_plate_status.setText(f"✓ {pname} ({len(holes)} holes)")
            self.table_live.setRowCount(len(holes))
            for r, h in enumerate(holes):
                hid = h.get("hole_id", f"H{r+1:02d}")
                nom = h.get("nominal_mm", 10.0)
                self.table_live.setItem(r, 0, QTableWidgetItem(hid))
                self.table_live.setItem(r, 1, QTableWidgetItem(f"{nom:.3f}"))
                self.table_live.setItem(r, 2, QTableWidgetItem("-"))
                self.table_live.setItem(r, 3, QTableWidgetItem("-"))
                self.table_live.setItem(r, 4, QTableWidgetItem(self.combo_model.currentText()))
                self.table_live.setItem(r, 5, QTableWidgetItem(self.controller.current_resolution_str()))
                self.table_live.setItem(r, 6, QTableWidgetItem(self.combo_height.currentText()))
                self.table_live.setItem(r, 7, QTableWidgetItem("Ready"))

            self._refresh_history_filters()
            self._update_live_telemetry_bar()
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load registration:\n{exc}")

    def inspect_current_frame(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "No Frame", "Start the camera first.")
            return

        if self.current_registration is None:
            QMessageBox.warning(self, "No Registration", "Load a plate registration JSON first.")
            return

        w = int(self.controller.camera_config.get("resolution_w", 3840))
        h = int(self.controller.camera_config.get("resolution_h", 2160))
        ht = self.combo_height.currentText()
        model_name = self.combo_model.currentText()
        tolerance = self.spin_tolerance.value()

        # Check calibration
        prof = self.controller.calibration.find_profile(ht, w, h)
        if prof is None or prof.camera_matrix is None or prof.H is None:
            msg = (
                f"❌ No valid calibration profile found for height '{ht}' and resolution {w}×{h}!\n\n"
                "Please open the 'Calibration' page and perform both 3D Intrinsic and Planar (H) "
                "calibration for this combination before inspecting."
            )
            QMessageBox.critical(self, "Calibration Missing", msg)
            return

        self.controller.set_active_profile(prof)
        K = self.controller.calibration.get_K(prof)
        D = self.controller.calibration.get_D(prof)
        H = self.controller.calibration.get_H(prof)

        frame = self.latest_frame.copy()

        # 1. Undistort full frame
        try:
            undistorted = cv2.undistort(frame, K, D)
        except Exception:
            undistorted = frame.copy()

        holes = self.current_registration.get("holes", [])
        annotated = undistorted.copy()
        meas_list = []
        deltas = []

        img_h, img_w = undistorted.shape[:2]

        for r, hole_data in enumerate(holes):
            hid = hole_data.get("hole_id", f"H{r+1:02d}")
            hname = hole_data.get("name", hid)
            nom = float(hole_data.get("nominal_mm", 10.0))
            center = hole_data.get("center", [img_w / 2, img_h / 2])
            size_px = float(hole_data.get("size", 100.0))

            cx, cy = float(center[0]), float(center[1])
            radius_px = max(20.0, size_px / 2.0)
            margin = int(radius_px * 1.5)

            x1 = max(0, int(cx - margin))
            y1 = max(0, int(cy - margin))
            x2 = min(img_w, int(cx + margin))
            y2 = min(img_h, int(cy + margin))

            crop = undistorted[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                continue

            # 2. Run Super-Resolution
            sr_scale = 1 if model_name == "RAW" else 4
            sr_crop = self.controller.sr.apply_sr(crop, model_name)

            # 3. Subpixel contour & circle measurement in physical mm
            meas = ObjectMeasurement(H)
            gray_crop, bin_crop = meas.preprocess(sr_crop, gaussian_kernel=3, threshold_mode="otsu", invert=True)
            cnts, areas = meas.extract_contours(bin_crop, min_area=30)
            best_cnt, _ = meas.select_best_hole_contour(cnts, areas, min_circularity=0.3)

            measured_d_mm = 0.0
            if best_cnt is not None:
                # Subpixel boundary extraction
                pts_sub, _ = meas.extract_boundary_subpixel(gray_crop, best_cnt, search_radius=4, normal_sample_count=9)
                if len(pts_sub) >= 5:
                    # Map from SR crop space back to full-frame undistorted pixel coordinates
                    u_full = x1 + pts_sub[:, 0] / float(sr_scale)
                    v_full = y1 + pts_sub[:, 1] / float(sr_scale)
                    pts_full = np.column_stack([u_full, v_full]).astype(np.float32).reshape(-1, 1, 2)

                    # Map to physical mm via H
                    pts_mm = cv2.perspectiveTransform(pts_full, H).reshape(-1, 2)
                    fit_res = ObjectMeasurement.fit_circle_least_squares(pts_mm)
                    if fit_res is not None:
                        measured_d_mm = float(fit_res["diameter_mm"])

            # Fallback to direct homography scale if circle fit failed
            if measured_d_mm <= 0.0:
                measured_d_mm = size_px * prof.scale_mm_per_px

            delta_d = measured_d_mm - nom
            deltas.append(delta_d)
            status = "PASS" if abs(delta_d) <= tolerance else "FAIL"
            status_color = (0, 220, 90) if status == "PASS" else (0, 0, 255)

            # Draw annotation on image
            cv2.circle(annotated, (int(cx), int(cy)), int(radius_px), status_color, 2)
            cv2.circle(annotated, (int(cx), int(cy)), 3, status_color, -1)
            label = f"{hname}: {measured_d_mm:.3f} mm (Δ{delta_d:+.3f})"
            cv2.putText(annotated, label, (int(cx - radius_px), int(cy + radius_px + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

            # Record measurement
            hm = HoleMeasurement(
                hole_id=hid,
                hole_name=hname,
                nominal_mm=nom,
                measured_mm=measured_d_mm,
                delta_mm=delta_d,
                center_x_px=cx,
                center_y_px=cy,
                diameter_px=size_px,
                status=status,
            )
            meas_list.append(hm)

            # Update live table
            self.table_live.setItem(r, 0, QTableWidgetItem(hid))
            self.table_live.setItem(r, 1, QTableWidgetItem(f"{nom:.3f}"))
            self.table_live.setItem(r, 2, QTableWidgetItem(f"{measured_d_mm:.3f}"))
            self.table_live.setItem(r, 3, QTableWidgetItem(f"{delta_d:+.3f}"))
            self.table_live.setItem(r, 4, QTableWidgetItem(model_name))
            self.table_live.setItem(r, 5, QTableWidgetItem(f"{w}×{h}"))
            self.table_live.setItem(r, 6, QTableWidgetItem(ht))

            st_item = QTableWidgetItem(status)
            if status == "PASS":
                st_item.setForeground(Qt.darkGreen)
            else:
                st_item.setForeground(Qt.red)
            self.table_live.setItem(r, 7, st_item)

        # Update viewport
        self.last_annotated_frame = annotated
        self.camera.set_frame(annotated)

        # 4. Calculate Aggregate Stats
        if deltas:
            bias = float(np.mean(deltas))
            mae = float(np.mean(np.abs(deltas)))
            sd = float(np.std(deltas))
            max_ae = float(np.max(np.abs(deltas)))
            self.lbl_stats_summary.setText(
                f"Bias: {bias:+.4f} mm | MAE: {mae:.4f} mm | SD: {sd:.4f} mm | MaxAE: {max_ae:.4f} mm"
            )
        else:
            bias = mae = sd = max_ae = 0.0

        # 5. Automatically save run to JSON & CSV (no silent loss)
        run_id = f"RUN_{uuid.uuid4().hex[:8].upper()}"
        plate_id = self.current_registration.get("registration_id", "PLATE_01")
        plate_name = self.current_registration.get("plate_name", plate_id)

        run = MeasurementRun(
            run_id=run_id,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            plate_id=plate_id,
            plate_name=plate_name,
            model=model_name,
            resolution=f"{w}x{h}",
            height_profile=ht,
            calibration_profile_id=prof.profile_id,
            tolerance_mm=tolerance,
            holes=meas_list,
            camera_settings=dict(self.controller.camera_config),
            bias_mm=bias,
            mae_mm=mae,
            sd_mm=sd,
            max_ae_mm=max_ae,
        )

        saved_path = self.controller.storage.save_run(run)
        self._refresh_history_filters()

    def _refresh_history_filters(self):
        # Refresh plate, model, res, hole filter dropdowns
        all_runs = self.controller.storage.load_all_runs()
        plates = sorted(list(set(r.plate_name for r in all_runs)))
        models = sorted(list(set(r.model for r in all_runs)))
        resolutions = sorted(list(set(r.resolution for r in all_runs)))
        holes = set()
        for r in all_runs:
            for h in r.holes:
                holes.add(h.hole_name)
        holes = sorted(list(holes))

        for combo, items in (
            (self.combo_f_plate, ["All Plates"] + plates),
            (self.combo_f_model, ["All Models"] + models),
            (self.combo_f_res, ["All Resolutions"] + resolutions),
            (self.combo_f_hole, ["All Holes"] + holes),
        ):
            curr = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            idx = combo.findText(curr)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)

        self._apply_history_filters()

    def _apply_history_filters(self):
        f_plate = self.combo_f_plate.currentText()
        f_model = self.combo_f_model.currentText()
        f_res = self.combo_f_res.currentText()
        f_hole = self.combo_f_hole.currentText()

        all_runs = self.controller.storage.load_all_runs()
        filtered_rows = []
        all_deltas = []

        for r in all_runs:
            if f_plate != "All Plates" and r.plate_name != f_plate:
                continue
            if f_model != "All Models" and r.model != f_model:
                continue
            if f_res != "All Resolutions" and r.resolution != f_res:
                continue

            for h in r.holes:
                if f_hole != "All Holes" and h.hole_name != f_hole:
                    continue
                filtered_rows.append((r, h))
                all_deltas.append(h.delta_mm)

        self.table_history.setRowCount(len(filtered_rows))
        for idx, (r, h) in enumerate(filtered_rows):
            self.table_history.setItem(idx, 0, QTableWidgetItem(r.timestamp))
            self.table_history.setItem(idx, 1, QTableWidgetItem(r.plate_name))
            self.table_history.setItem(idx, 2, QTableWidgetItem(h.hole_name))
            self.table_history.setItem(idx, 3, QTableWidgetItem(f"{h.nominal_mm:.3f}"))
            self.table_history.setItem(idx, 4, QTableWidgetItem(f"{h.measured_mm:.3f}"))
            self.table_history.setItem(idx, 5, QTableWidgetItem(f"{h.delta_mm:+.3f}"))
            self.table_history.setItem(idx, 6, QTableWidgetItem(r.model))
            self.table_history.setItem(idx, 7, QTableWidgetItem(r.resolution))

            st_item = QTableWidgetItem(h.status)
            st_item.setForeground(Qt.darkGreen if h.status == "PASS" else Qt.red)
            self.table_history.setItem(idx, 8, st_item)

        if all_deltas:
            b = np.mean(all_deltas)
            m = np.mean(np.abs(all_deltas))
            s = np.std(all_deltas)
            mx = np.max(np.abs(all_deltas))
            self.lbl_hist_stats.setText(
                f"Records: {len(filtered_rows)} | Bias: {b:+.4f} mm | MAE: {m:.4f} mm | SD: {s:.4f} mm | MaxAE: {mx:.4f} mm"
            )
        else:
            self.lbl_hist_stats.setText("Filtered: 0 records")

    def _export_filtered_csv(self):
        f_plate = self.combo_f_plate.currentText()
        f_model = self.combo_f_model.currentText()
        f_res = self.combo_f_res.currentText()

        all_runs = self.controller.storage.load_all_runs()
        runs_to_export = []
        for r in all_runs:
            if f_plate != "All Plates" and r.plate_name != f_plate:
                continue
            if f_model != "All Models" and r.model != f_model:
                continue
            if f_res != "All Resolutions" and r.resolution != f_res:
                continue
            runs_to_export.append(r)

        if not runs_to_export:
            QMessageBox.information(self, "No Records", "No records match the current filter.")
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Filtered CSV", "filtered_measurements.csv", "CSV Files (*.csv)"
        )
        if not out_path:
            return

        self.controller.storage.export_filtered_csv(runs_to_export, Path(out_path))
        QMessageBox.information(self, "Export Complete", f"✓ Exported {len(runs_to_export)} runs to:\n{out_path}")

    def on_activated(self):
        self._refresh_models_list()
        self._refresh_height_profiles()
        self._refresh_history_filters()
        self._update_live_telemetry_bar()
        self.last_annotated_frame = None
