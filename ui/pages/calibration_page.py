"""
Calibration Page for 3D Intrinsic & 2D Planar Metric Calibration.
Supports saving and switching calibration profiles per (working height + resolution).
Provides digital ruler tool for physical distance verification.
"""

from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
    QDoubleSpinBox, QSpinBox, QFrame, QMessageBox, QTabWidget,
    QCheckBox, QTableWidget, QTableWidgetItem, QComboBox, QLineEdit,
    QFileDialog
)
from ui.widgets.camera_view import CameraView
from camera_intrinsic_calibration import IntrinsicCalibration
from planar_calibration import PlanarCalibration
from core.calibration_manager import CalibrationProfile


class CalibrationPage(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None

        # Calibrator objects
        self.intrinsic_calib = None
        self.planar_calib = None
        self.undistort_active = False

        # Ruler points for planar validation
        self.ruler_points = []

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # ── Left: Interactive Camera View with Zoom & Pan ────────
        left = QVBoxLayout()
        left.setSpacing(8)
        self.camera = CameraView("CHARUCO CALIBRATION & DIGITAL RULER")
        self.camera.image_clicked.connect(self._on_image_clicked)
        left.addWidget(self.camera, 1)

        # Active Profile Info Banner under camera
        self.lbl_profile_status = QLabel("Active Profile: None")
        self.lbl_profile_status.setStyleSheet(
            "font-size:9.5pt;font-weight:700;color:#1D4ED8;background:#EFF6FF;padding:6px 12px;border-radius:6px;"
        )
        left.addWidget(self.lbl_profile_status)

        root.addLayout(left, 7)

        # ── Right: Profile Management & Calibration Panels ──────
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(16, 14, 16, 14)
        right.setSpacing(10)

        title = QLabel("CALIBRATION PROFILES")
        title.setObjectName("section")
        right.addWidget(title)

        # Profile selection & creation card
        prof_box = QFrame()
        prof_box.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px;")
        prof_layout = QVBoxLayout(prof_box)
        prof_layout.setSpacing(6)

        row_prof = QHBoxLayout()
        row_prof.addWidget(QLabel("Select Profile:"))
        self.combo_profiles = QComboBox()
        self.combo_profiles.currentIndexChanged.connect(self._on_profile_selected)
        row_prof.addWidget(self.combo_profiles, 1)
        prof_layout.addLayout(row_prof)

        row_ht = QHBoxLayout()
        row_ht.addWidget(QLabel("Working Height:"))
        self.edit_height = QLineEdit("25cm")
        self.edit_height.setPlaceholderText("e.g. 25cm, 30cm")
        row_ht.addWidget(self.edit_height)

        self.lbl_cur_res = QLabel("3840×2160")
        self.lbl_cur_res.setStyleSheet("font-weight:700;color:#0F172A;")
        row_ht.addWidget(QLabel("Res:"))
        row_ht.addWidget(self.lbl_cur_res)
        prof_layout.addLayout(row_ht)

        btn_prof_row = QHBoxLayout()
        self.btn_new_profile = QPushButton("+ New Profile")
        self.btn_new_profile.setObjectName("secondary")
        self.btn_new_profile.clicked.connect(self._create_new_profile)
        btn_prof_row.addWidget(self.btn_new_profile)

        self.btn_save_profile = QPushButton("💾 Save Profile")
        self.btn_save_profile.setObjectName("primary")
        self.btn_save_profile.clicked.connect(self._save_current_profile)
        btn_prof_row.addWidget(self.btn_save_profile)

        self.btn_del_profile = QPushButton("🗑 Delete")
        self.btn_del_profile.setObjectName("danger")
        self.btn_del_profile.clicked.connect(self._delete_current_profile)
        btn_prof_row.addWidget(self.btn_del_profile)
        prof_layout.addLayout(btn_prof_row)

        right.addWidget(prof_box)

        # ── Simple multi-photo scale calibration ─────────────────
        simple_box = QFrame()
        simple_box.setStyleSheet("background:#FFFBEB;border:1px solid #F59E0B;border-radius:8px;padding:8px;")
        simple_layout = QVBoxLayout(simple_box)
        simple_layout.setSpacing(6)
        lbl_simple = QLabel("KALIBRASI SIMPLE (MULTI FOTO)")
        lbl_simple.setStyleSheet("font-weight:800;font-size:9.5pt;color:#92400E;")
        simple_layout.addWidget(lbl_simple)
        lbl_simple_desc = QLabel(
            "Pilih beberapa foto papan ChArUco sekaligus. Skala mm/px "
            "dihitung per foto dari jarak antar sudut papan, lalu "
            "digabung dengan median. Hasilnya disimpan sebagai profil "
            "dengan skala saja, langsung bisa dipakai pengukuran."
        )
        lbl_simple_desc.setWordWrap(True)
        lbl_simple_desc.setStyleSheet("font-size:8.5pt;color:#78350F;")
        simple_layout.addWidget(lbl_simple_desc)
        self.btn_simple_calib = QPushButton("📁 Pilih Foto Papan (bisa banyak)…")
        self.btn_simple_calib.setObjectName("primary")
        self.btn_simple_calib.clicked.connect(self._run_simple_calibration)
        simple_layout.addWidget(self.btn_simple_calib)
        self.lbl_simple_status = QLabel("Belum ada kalibrasi simple.")
        self.lbl_simple_status.setWordWrap(True)
        self.lbl_simple_status.setStyleSheet("font-size:8.5pt;color:#334155;")
        simple_layout.addWidget(self.lbl_simple_status)
        right.addWidget(simple_box)

        # ChArUco Board Configuration
        board_group = QFrame()
        board_layout = QVBoxLayout(board_group)
        board_layout.setContentsMargins(0, 0, 0, 0)
        board_layout.setSpacing(4)

        lbl_board = QLabel("ChArUco Board Setup:")
        lbl_board.setStyleSheet("font-weight:700;font-size:9pt;color:#334155;")
        board_layout.addWidget(lbl_board)

        param_grid = QHBoxLayout()
        self.spin_square = QDoubleSpinBox()
        self.spin_square.setRange(5, 200)
        self.spin_square.setValue(35.0)
        self.spin_square.setSuffix(" mm")
        self.spin_square.valueChanged.connect(self._recreate_calibrators)

        self.spin_marker = QDoubleSpinBox()
        self.spin_marker.setRange(5, 200)
        self.spin_marker.setValue(20.0)
        self.spin_marker.setSuffix(" mm")
        self.spin_marker.valueChanged.connect(self._recreate_calibrators)

        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(3, 20)
        self.spin_cols.setValue(5)
        self.spin_cols.valueChanged.connect(self._recreate_calibrators)

        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(3, 20)
        self.spin_rows.setValue(7)
        self.spin_rows.valueChanged.connect(self._recreate_calibrators)

        for lbl, w in (("Square", self.spin_square), ("Marker", self.spin_marker), ("Cols", self.spin_cols), ("Rows", self.spin_rows)):
            col_l = QVBoxLayout()
            col_l.addWidget(QLabel(lbl))
            col_l.addWidget(w)
            param_grid.addLayout(col_l)

        board_layout.addLayout(param_grid)
        right.addWidget(board_group)

        # ── Calibration Tabs (Intrinsic vs Planar) ───────────────
        self.tabs = QTabWidget()

        # Tab 1: Intrinsic 3D Distortion (K, D)
        tab_intrinsic = QWidget()
        int_layout = QVBoxLayout(tab_intrinsic)
        int_layout.setSpacing(8)

        self.chk_undistort = QCheckBox("Show Undistorted Live Stream")
        self.chk_undistort.toggled.connect(self._on_toggle_undistort)
        int_layout.addWidget(self.chk_undistort)

        self.btn_capture_view = QPushButton("📸 Capture View")
        self.btn_capture_view.setObjectName("secondary")
        self.btn_capture_view.clicked.connect(self.capture_intrinsic_view)
        int_layout.addWidget(self.btn_capture_view)

        btn_views_row = QHBoxLayout()
        self.btn_remove_view = QPushButton("Remove Last")
        self.btn_remove_view.setObjectName("secondary")
        self.btn_remove_view.clicked.connect(self.remove_last_view)
        btn_views_row.addWidget(self.btn_remove_view)

        self.btn_clear_views = QPushButton("Clear All")
        self.btn_clear_views.setObjectName("secondary")
        self.btn_clear_views.clicked.connect(self.clear_views)
        btn_views_row.addWidget(self.btn_clear_views)
        int_layout.addLayout(btn_views_row)

        self.btn_calibrate_int = QPushButton("⚡ Calibrate Intrinsics (K, D)")
        self.btn_calibrate_int.setObjectName("primary")
        self.btn_calibrate_int.clicked.connect(self.calibrate_intrinsics)
        int_layout.addWidget(self.btn_calibrate_int)

        self.lbl_int_status = QLabel("Need at least 5 diverse views.")
        self.lbl_int_status.setWordWrap(True)
        self.lbl_int_status.setObjectName("muted")
        int_layout.addWidget(self.lbl_int_status)
        int_layout.addStretch(1)

        self.tabs.addTab(tab_intrinsic, "Intrinsic (3D)")

        # Tab 2: Planar Homography Metric (H)
        tab_planar = QWidget()
        pl_layout = QVBoxLayout(tab_planar)
        pl_layout.setSpacing(8)

        self.btn_compute_h = QPushButton("📐 Compute Planar Homography (H)")
        self.btn_compute_h.setObjectName("primary")
        self.btn_compute_h.clicked.connect(self.compute_planar_homography)
        pl_layout.addWidget(self.btn_compute_h)

        btn_ruler_row = QHBoxLayout()
        self.btn_clear_ruler = QPushButton("Clear Ruler Points")
        self.btn_clear_ruler.setObjectName("secondary")
        self.btn_clear_ruler.clicked.connect(self.clear_ruler)
        btn_ruler_row.addWidget(self.btn_clear_ruler)
        pl_layout.addLayout(btn_ruler_row)

        self.lbl_planar_status = QLabel("Place ChArUco board flat under lens and compute H.")
        self.lbl_planar_status.setWordWrap(True)
        self.lbl_planar_status.setObjectName("muted")
        pl_layout.addWidget(self.lbl_planar_status)

        self.table_planar = QTableWidget(0, 2)
        self.table_planar.setHorizontalHeaderLabels(["Metric", "Value"])
        self.table_planar.horizontalHeader().setStretchLastSection(True)
        pl_layout.addWidget(self.table_planar, 1)

        self.tabs.addTab(tab_planar, "Planar Metric (H)")
        right.addWidget(self.tabs, 1)

        root.addWidget(panel, 3)

        # Initialize calibrators
        self._recreate_calibrators()

        # Connect live frames
        controller.frame_ready.connect(self._on_frame)

        # Refresh profiles list
        self.refresh_profiles_list()

    def refresh_profiles_list(self):
        self.combo_profiles.blockSignals(True)
        self.combo_profiles.clear()
        profiles = self.controller.calibration.list_profiles()

        if self.latest_frame is not None:
            cur_h, cur_w = self.latest_frame.shape[:2]
        else:
            cur_w = int(self.controller.camera_config.get("resolution_w", 3840))
            cur_h = int(self.controller.camera_config.get("resolution_h", 2160))
        self.lbl_cur_res.setText(f"{cur_w}×{cur_h}")

        current_height = self.edit_height.text().strip() or "25cm"
        match_idx = -1
        for i, p in enumerate(profiles):
            has_k = "K:✓" if p.camera_matrix is not None else "K:✗"
            has_h = "H:✓" if p.H is not None else "H:✗"
            scale_str = f"{p.scale_mm_per_px:.4f}mm/px" if p.scale_mm_per_px > 0 else ""
            label = f"{p.height_label} @ {p.resolution_w}x{p.resolution_h} ({has_k}, {has_h}) {scale_str}".strip()
            self.combo_profiles.addItem(label, p.profile_id)
            if (p.height_label == current_height and p.resolution_w == cur_w
                    and p.resolution_h == cur_h and match_idx == -1):
                match_idx = i

        self.combo_profiles.addItem("+ Create New Profile", "NEW")

        if match_idx >= 0:
            self.combo_profiles.setCurrentIndex(match_idx)
            self._load_profile_into_ui(profiles[match_idx])
        else:
            self.combo_profiles.setCurrentIndex(self.combo_profiles.count() - 1)
            self._create_new_profile()

        self.combo_profiles.blockSignals(False)

    def _on_profile_selected(self, index):
        pid = self.combo_profiles.itemData(index)
        if pid == "NEW":
            self._create_new_profile()
            return
        p = self.controller.calibration.load_profile(pid)
        if p:
            self._load_profile_into_ui(p)

    def _load_profile_into_ui(self, p: CalibrationProfile):
        # Calibration state must never leak between profiles.
        self._recreate_calibrators()
        self.intrinsic_calib.all_charuco_corners.clear()
        self.intrinsic_calib.all_charuco_ids.clear()
        self.intrinsic_calib.image_size = (p.resolution_w, p.resolution_h)
        self.planar_calib.image_width = p.resolution_w
        self.planar_calib.image_height = p.resolution_h
        self.planar_calib.H = None
        self.planar_calib.H_inv = None
        self.chk_undistort.blockSignals(True)
        self.chk_undistort.setChecked(False)
        self.chk_undistort.blockSignals(False)
        self.undistort_active = False

        self.controller.set_active_profile(p)
        self.edit_height.setText(p.height_label)
        self.lbl_cur_res.setText(f"{p.resolution_w}×{p.resolution_h}")

        # Load K, D into intrinsic calibrator
        if p.camera_matrix is not None and p.dist_coeffs is not None:
            self.intrinsic_calib.camera_matrix = np.array(p.camera_matrix, dtype=np.float64)
            self.intrinsic_calib.dist_coeffs = np.array(p.dist_coeffs, dtype=np.float64)
            self.intrinsic_calib.calibration_rms = p.intrinsic_rms
            self.chk_undistort.setEnabled(True)
            self.lbl_int_status.setText(f"✓ Intrinsic K, D loaded. RMS error: {p.intrinsic_rms:.4f} px.")
        else:
            self.intrinsic_calib.camera_matrix = None
            self.intrinsic_calib.dist_coeffs = None
            self.intrinsic_calib.calibration_rms = None
            self.chk_undistort.setEnabled(False)
            self.lbl_int_status.setText("Intrinsic K,D are not calibrated for this profile.")

        # H is usable only when its coordinate domain is explicitly known.
        if p.H is not None and p.coordinate_domain == "undistorted":
            self.planar_calib.H = np.array(p.H, dtype=np.float64)
            self.planar_calib.H_inv = np.array(p.H_inv, dtype=np.float64) if p.H_inv is not None else np.linalg.inv(self.planar_calib.H)
            self._update_planar_table(p)
            self.lbl_planar_status.setText(
                f"✓ Planar H loaded (undistorted). RMSE: {p.planar_fit_rmse:.4f} mm."
            )
        else:
            self.planar_calib.H = None
            self.planar_calib.H_inv = None
            self.table_planar.setRowCount(0)
            if p.H is not None:
                self.lbl_planar_status.setText(
                    "⚠ Existing H has unknown coordinate domain. Recompute H for this profile."
                )
            else:
                self.lbl_planar_status.setText("Planar H is not calibrated for this profile.")

        self._update_profile_banner(p)

    def _update_profile_banner(self, p: CalibrationProfile):
        has_k = "K:✓" if p.camera_matrix is not None else "K:✗"
        has_h = "H:✓" if p.H is not None else "H:✗"
        self.lbl_profile_status.setText(
            f"Active: {p.height_label} @ {p.resolution_w}×{p.resolution_h} [{has_k}, {has_h}] | "
            f"Scale: {p.scale_mm_per_px:.4f} mm/px ({1.0/p.scale_mm_per_px:.1f} px/mm)" if p.scale_mm_per_px > 0 else
            f"Active: {p.height_label} @ {p.resolution_w}×{p.resolution_h} [{has_k}, {has_h}]"
        )

    def _run_simple_calibration(self):
        """Simple scale calibration pooled over multiple board photos."""
        from core.simple_calibration import calibrate_simple

        paths, _ = QFileDialog.getOpenFileNames(
            self, "Pilih Foto Papan ChArUco (bisa banyak)", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff)",
        )
        if not paths:
            return
        images, names = [], []
        for path in paths:
            img = cv2.imread(path)
            if img is not None:
                images.append(img)
                names.append(Path(path).name)
        if not images:
            QMessageBox.warning(self, "Kalibrasi Simple", "Tidak ada foto yang bisa dibaca.")
            return

        result = calibrate_simple(
            images,
            square_size_mm=float(self.spin_square.value()),
            marker_size_mm=float(self.spin_marker.value()),
            pattern_size=(int(self.spin_cols.value()), int(self.spin_rows.value())),
        )
        lines = []
        for name, per in zip(names, result["per_photo"]):
            if per is None:
                lines.append(f"✗ {name}: papan tidak terdeteksi")
            else:
                lines.append(
                    f"✓ {name}: {per['scale_mm_per_px']:.5f} mm/px "
                    f"({per['n_corners']} sudut)"
                )
        if result["scale_mm_per_px"] is None:
            self.lbl_simple_status.setText("\n".join(lines))
            QMessageBox.warning(
                self, "Kalibrasi Simple",
                "Papan tidak terdeteksi di semua foto. Profil tidak dibuat.",
            )
            return

        scale = float(result["scale_mm_per_px"])
        h, w = images[0].shape[:2]
        ht = self.edit_height.text().strip() or "25cm"
        p = self.controller.calibration.find_profile(ht, w, h)
        if p is None:
            p = self.controller.calibration.new_profile(ht, w, h)
        p.scale_mm_per_px = scale
        p.notes = "Simple multi-photo: " + "; ".join(
            f"{n}={per['scale_mm_per_px']:.5f}" if per else f"{n}=gagal"
            for n, per in zip(names, result["per_photo"])
        )
        path = self.controller.calibration.save_profile(p)
        self.controller.set_active_profile(p)
        self.refresh_profiles_list()
        self._load_profile_into_ui(p)
        lines.append(
            f"→ Skala gabungan (median {result['n_ok']} foto): {scale:.5f} mm/px "
            f"({1.0 / scale:.2f} px/mm), disimpan ke profil '{p.height_label}' ({path.name})."
        )
        self.lbl_simple_status.setText("\n".join(lines))

    def _create_new_profile(self):
        if self.latest_frame is not None:
            h, w = self.latest_frame.shape[:2]
        else:
            w = int(self.controller.camera_config.get("resolution_w", 3840))
            h = int(self.controller.camera_config.get("resolution_h", 2160))
        ht = self.edit_height.text().strip() or "25cm"
        existing = self.controller.calibration.find_profile(ht, w, h)
        if existing is not None:
            self._load_profile_into_ui(existing)
            self.lbl_int_status.setText("Existing profile loaded. Recalibrate only if intentionally required.")
            return

        p = self.controller.calibration.new_profile(ht, w, h)
        self.controller.set_active_profile(p)
        self._recreate_calibrators()
        self.intrinsic_calib.image_size = (w, h)
        self.planar_calib.image_width = w
        self.planar_calib.image_height = h
        self._update_profile_banner(p)
        self.lbl_int_status.setText("New profile created. Capture at least 5 views for 3D calibration.")
        self.lbl_planar_status.setText("Compute Planar H for this profile.")
        self.table_planar.setRowCount(0)

    def _save_current_profile(self):
        p = self.controller.active_profile
        if p is None:
            return
        p.height_label = self.edit_height.text().strip() or p.height_label
        path = self.controller.calibration.save_profile(p)
        QMessageBox.information(self, "Profile Saved", f"✓ Saved calibration profile '{p.height_label}' to:\n{path.name}")
        self.refresh_profiles_list()

    def _delete_current_profile(self):
        p = self.controller.active_profile
        if p is None:
            return
        reply = QMessageBox.question(self, "Delete Profile", f"Delete profile {p.height_label}?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.controller.calibration.delete_profile(p.profile_id)
            self.refresh_profiles_list()

    def _recreate_calibrators(self):
        sq = self.spin_square.value()
        mk = self.spin_marker.value()
        cols = self.spin_cols.value()
        rows = self.spin_rows.value()
        self.intrinsic_calib = IntrinsicCalibration(sq, mk, (cols, rows))
        self.planar_calib = PlanarCalibration(square_size_mm=sq, marker_size_mm=mk, pattern_size=(cols, rows))

    def _on_toggle_undistort(self, checked):
        self.undistort_active = checked

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if not self.camera.isVisible():
            return

        display = frame.copy()

        # Undistort preview if checked
        if self.undistort_active and self.intrinsic_calib and self.intrinsic_calib.camera_matrix is not None:
            try:
                display = self.intrinsic_calib.undistort_image(display)
            except Exception:
                pass

        tab_idx = self.tabs.currentIndex()
        if tab_idx == 0:
            # Intrinsic live corner feedback
            ok, corners, ids = self.intrinsic_calib.add_frame(display)
            if ok and corners is not None and ids is not None and len(corners) > 0:
                cv2.aruco.drawDetectedCornersCharuco(display, corners, ids, (0, 255, 0))
                diverse, reason = self.intrinsic_calib.check_diversity(corners, ids)
                text = "READY TO CAPTURE" if diverse else f"Duplicate: {reason}"
                color = (0, 255, 0) if diverse else (0, 165, 255)
                cv2.putText(display, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            else:
                cv2.putText(display, "ChArUco board not detected", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

            cnt_txt = f"Captured Views: {len(self.intrinsic_calib.all_charuco_corners)}"
            cv2.putText(display, cnt_txt, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

        elif tab_idx == 1:
            # Digital ruler overlay
            p = self.controller.active_profile
            for pt in self.ruler_points:
                cv2.circle(display, (int(pt[0]), int(pt[1])), 6, (0, 255, 255), -1)

            if len(self.ruler_points) >= 2 and p and p.H is not None:
                p1, p2 = self.ruler_points[-2], self.ruler_points[-1]
                cv2.line(display, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 255), 2)
                try:
                    H = np.array(p.H, dtype=np.float64)
                    pts = np.array([[p1[0], p1[1]], [p2[0], p2[1]]], dtype=np.float32).reshape(-1, 1, 2)
                    pts_mm = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
                    dist_mm = float(np.hypot(pts_mm[1, 0] - pts_mm[0, 0], pts_mm[1, 1] - pts_mm[0, 1]))
                    mid_x, mid_y = int((p1[0] + p2[0]) / 2), int((p1[1] + p2[1]) / 2)
                    cv2.putText(display, f"{dist_mm:.2f} mm", (mid_x + 10, mid_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                except Exception:
                    pass

        self.camera.set_frame(display)

    def capture_intrinsic_view(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "Camera", "Start camera first.")
            return

        frame = self.latest_frame.copy()
        ok, corners, ids = self.intrinsic_calib.add_frame(frame)
        if not ok or corners is None or ids is None or len(corners) < 6:
            self.lbl_int_status.setText("❌ Board not detected. Ensure board is visible and clear.")
            return

        diverse, reason = self.intrinsic_calib.check_diversity(corners, ids)
        if not diverse:
            self.lbl_int_status.setText(f"⚠ Cannot capture: {reason}")
            return

        self.intrinsic_calib.commit_frame(corners, ids)
        n = len(self.intrinsic_calib.all_charuco_corners)
        self.lbl_int_status.setText(f"✓ View {n} captured ({len(corners)} corners).")

    def remove_last_view(self):
        if self.intrinsic_calib and self.intrinsic_calib.all_charuco_corners:
            self.intrinsic_calib.all_charuco_corners.pop()
            self.intrinsic_calib.all_charuco_ids.pop()
            self.lbl_int_status.setText(f"Views remaining: {len(self.intrinsic_calib.all_charuco_corners)}")

    def clear_views(self):
        if self.intrinsic_calib:
            self.intrinsic_calib.all_charuco_corners.clear()
            self.intrinsic_calib.all_charuco_ids.clear()
            self.lbl_int_status.setText("All views cleared.")

    def calibrate_intrinsics(self):
        if not self.intrinsic_calib or len(self.intrinsic_calib.all_charuco_corners) < 5:
            QMessageBox.warning(self, "Calibration", "Capture at least 5 diverse views first.")
            return

        try:
            rms = self.intrinsic_calib.calibrate()
            p = self.controller.active_profile
            if p:
                p.camera_matrix = self.intrinsic_calib.camera_matrix.tolist()
                p.dist_coeffs = self.intrinsic_calib.dist_coeffs.tolist()
                p.intrinsic_rms = float(rms)
                p.num_views = len(self.intrinsic_calib.all_charuco_corners)
                self.controller.calibration.save_profile(p)
                self._update_profile_banner(p)

            self.chk_undistort.setEnabled(True)
            msg = f"✓ Calibrated Intrinsics!\nRMS Error: {rms:.4f} px\nSaved into profile '{p.height_label}'."
            self.lbl_int_status.setText(msg)
            QMessageBox.information(self, "Intrinsic Calibration", msg)
        except Exception as exc:
            QMessageBox.critical(self, "Calibration Failed", f"Error:\n{exc}")

    def compute_planar_homography(self):
        if self.latest_frame is None:
            QMessageBox.warning(self, "Camera", "Start camera first.")
            return

        p = self.controller.active_profile
        if p is None or p.camera_matrix is None or p.dist_coeffs is None:
            QMessageBox.warning(self, "Intrinsic Calibration Required",
                                "Calibrate K,D for this exact resolution profile before computing planar H.")
            return
        frame = self.latest_frame.copy()
        if (frame.shape[1], frame.shape[0]) != (p.resolution_w, p.resolution_h):
            QMessageBox.critical(self, "Resolution Mismatch",
                                 f"Profile is {p.resolution_w}×{p.resolution_h}, but live frame is {frame.shape[1]}×{frame.shape[0]}.")
            return
        try:
            frame = cv2.undistort(frame, np.asarray(p.camera_matrix, dtype=np.float64),
                                  np.asarray(p.dist_coeffs, dtype=np.float64))
        except Exception as exc:
            QMessageBox.critical(self, "Undistortion Failed", str(exc))
            return
        corners, ids = self.planar_calib.detect_pattern(frame)
        if corners is None or len(corners) < 4:
            self.lbl_planar_status.setText("❌ ChArUco pattern not found on current frame.")
            return

        try:
            H, inliers = self.planar_calib.calculate_homography(corners, ids)
            metrics = self.planar_calib.validate_calibration(corners, ids)
            cv_metrics = self.planar_calib.run_cross_validation(corners, ids)

            # Compute approximate scale mm/px from H
            H_inv = np.linalg.inv(H)
            p0 = cv2.perspectiveTransform(np.array([[[100, 100]]], dtype=np.float32), H)[0][0]
            p1 = cv2.perspectiveTransform(np.array([[[200, 100]]], dtype=np.float32), H)[0][0]
            scale_mm_per_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 100.0)

            p = self.controller.active_profile
            if p:
                p.H = H.tolist()
                p.H_inv = H_inv.tolist()
                p.coordinate_domain = "undistorted"
                p.planar_fit_rmse = float(metrics.get("fit_rmse_mm", 0.0))
                p.planar_cv_rmse = float(cv_metrics.get("cv_rmse_mm", 0.0))
                p.planar_inliers = int(self.planar_calib.number_final_inliers)
                p.planar_total = int(self.planar_calib.number_detected_corners)
                p.scale_mm_per_px = scale_mm_per_px
                self.controller.calibration.save_profile(p)
                self._update_profile_banner(p)
                self._update_planar_table(p)

            self.lbl_planar_status.setText(f"✓ Saved H to profile '{p.height_label}'. Scale: {scale_mm_per_px:.4f} mm/px.")
        except Exception as exc:
            self.lbl_planar_status.setText(f"❌ Planar error: {exc}")

    def _update_planar_table(self, p: CalibrationProfile):
        items = [
            ("Inliers", f"{p.planar_inliers} / {p.planar_total}"),
            ("Fit RMSE", f"{p.planar_fit_rmse:.4f} mm"),
            ("CV RMSE", f"{p.planar_cv_rmse:.4f} mm"),
            ("Scale (mm/px)", f"{p.scale_mm_per_px:.4f} mm/px"),
            ("Density (px/mm)", f"{1.0 / p.scale_mm_per_px:.2f} px/mm" if p.scale_mm_per_px > 0 else "-"),
        ]
        self.table_planar.setRowCount(len(items))
        for r, (k, v) in enumerate(items):
            self.table_planar.setItem(r, 0, QTableWidgetItem(k))
            self.table_planar.setItem(r, 1, QTableWidgetItem(v))

    def _on_image_clicked(self, x, y):
        if self.tabs.currentIndex() == 1:
            self.ruler_points.append((x, y))
            if len(self.ruler_points) > 2:
                self.ruler_points = self.ruler_points[-2:]

    def clear_ruler(self):
        self.ruler_points.clear()

    def on_activated(self):
        self.refresh_profiles_list()
