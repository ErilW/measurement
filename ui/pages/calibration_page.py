from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.calibration_manager import CalibrationProfile
from core.chessboard_calibration import (
    calibrate_intrinsics,
    chessboard_scale,
    find_chessboard,
    planar_homography,
)
from ui.widgets.camera_view import CameraView


class CalibrationPage(QWidget):
    """Chessboard calibration.

    One target only: a printed chessboard. Views are collected from
    the camera or from photos picked in the folder tree on the left;
    the picked photo is shown in the centre view, and Capture View
    adds whatever is currently displayed. From the views: simple
    scale (pooled), intrinsics (K, D), or a planar homography H.
    """

    def __init__(self, controller) -> None:
        super().__init__()
        self.controller = controller
        self.latest_frame = None
        self.file_frame = None
        self.file_path: str | None = None
        self.views: list[np.ndarray] = []
        self.ruler_points: list[tuple[float, float]] = []
        self.undistort_active = False

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ── Center: view ──────────────────────────────────────────
        center = QVBoxLayout()
        self.lbl_profile_banner = QLabel("No active calibration profile")
        self.lbl_profile_banner.setObjectName("banner")
        center.addWidget(self.lbl_profile_banner)

        self.camera = CameraView("CALIBRATION VIEW")
        self.camera.image_clicked.connect(self._on_image_clicked)
        center.addWidget(self.camera, 1)
        root.addLayout(center, 1)

        # ── Right: controls ───────────────────────────────────────
        panel = QWidget()
        panel.setFixedWidth(390)
        right = QVBoxLayout(panel)
        right.setContentsMargins(4, 4, 4, 4)
        right.setSpacing(8)

        lbl_profiles = QLabel("CALIBRATION PROFILES")
        lbl_profiles.setStyleSheet("font-weight:700;font-size:9.5pt;color:#334155;")
        right.addWidget(lbl_profiles)

        row_sel = QHBoxLayout()
        row_sel.addWidget(QLabel("Select Profile:"))
        self.combo_profiles = QComboBox()
        self.combo_profiles.currentIndexChanged.connect(self._on_profile_selected)
        row_sel.addWidget(self.combo_profiles, 1)
        right.addLayout(row_sel)

        row_h = QHBoxLayout()
        row_h.addWidget(QLabel("Working Height:"))
        self.edit_height = QLineEdit("25cm")
        row_h.addWidget(self.edit_height, 1)
        row_h.addWidget(QLabel("Res:"))
        self.lbl_cur_res = QLabel("—")
        row_h.addWidget(self.lbl_cur_res)
        right.addLayout(row_h)

        row_btns = QHBoxLayout()
        self.btn_new_profile = QPushButton("+ New Profile")
        self.btn_new_profile.setObjectName("secondary")
        self.btn_new_profile.clicked.connect(self._create_new_profile)
        row_btns.addWidget(self.btn_new_profile)
        self.btn_save_profile = QPushButton("💾 Save Profile")
        self.btn_save_profile.setObjectName("secondary")
        self.btn_save_profile.clicked.connect(self._save_current_profile)
        row_btns.addWidget(self.btn_save_profile)
        self.btn_delete_profile = QPushButton("🗑")
        self.btn_delete_profile.setObjectName("secondary")
        self.btn_delete_profile.clicked.connect(self._delete_current_profile)
        row_btns.addWidget(self.btn_delete_profile)
        right.addLayout(row_btns)

        # Chessboard setup
        lbl_board = QLabel("Chessboard Setup (inner corners):")
        lbl_board.setStyleSheet("font-weight:700;font-size:9pt;color:#334155;")
        right.addWidget(lbl_board)
        param_grid = QHBoxLayout()
        self.spin_square = QDoubleSpinBox()
        self.spin_square.setRange(5, 200)
        self.spin_square.setValue(35.0)
        self.spin_square.setSuffix(" mm")
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(2, 30)
        self.spin_cols.setValue(6)
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(2, 30)
        self.spin_rows.setValue(4)
        for lbl, w in (("Square", self.spin_square), ("Cols", self.spin_cols), ("Rows", self.spin_rows)):
            col_l = QVBoxLayout()
            col_l.addWidget(QLabel(lbl))
            col_l.addWidget(w)
            param_grid.addLayout(col_l)
        right.addLayout(param_grid)

        # Views
        lbl_views = QLabel("Calibration Views:")
        lbl_views.setStyleSheet("font-weight:700;font-size:9pt;color:#334155;")
        right.addWidget(lbl_views)
        self.btn_capture_view = QPushButton("📸 Capture View")
        self.btn_capture_view.setObjectName("primary")
        self.btn_capture_view.clicked.connect(self.capture_view)
        right.addWidget(self.btn_capture_view)
        row_views = QHBoxLayout()
        self.btn_remove_view = QPushButton("Remove Last")
        self.btn_remove_view.setObjectName("secondary")
        self.btn_remove_view.clicked.connect(self.remove_last_view)
        row_views.addWidget(self.btn_remove_view)
        self.btn_clear_views = QPushButton("Clear All")
        self.btn_clear_views.setObjectName("secondary")
        self.btn_clear_views.clicked.connect(self.clear_views)
        row_views.addWidget(self.btn_clear_views)
        right.addLayout(row_views)
        self.lbl_views = QLabel("Views: 0")
        self.lbl_views.setObjectName("muted")
        right.addWidget(self.lbl_views)

        # Actions
        self.btn_simple = QPushButton("⚖ Kalibrasi Simple (Skala dari Views)")
        self.btn_simple.setObjectName("primary")
        self.btn_simple.clicked.connect(self.run_simple_scale)
        right.addWidget(self.btn_simple)

        self.btn_intrinsic = QPushButton("⚡ Calibrate Intrinsics (K, D)")
        self.btn_intrinsic.setObjectName("secondary")
        self.btn_intrinsic.clicked.connect(self.run_intrinsics)
        right.addWidget(self.btn_intrinsic)

        self.btn_planar = QPushButton("📐 Compute Planar Homography (H)")
        self.btn_planar.setObjectName("secondary")
        self.btn_planar.clicked.connect(self.run_planar)
        right.addWidget(self.btn_planar)

        self.chk_undistort = QCheckBox("Show Undistorted Live Stream")
        self.chk_undistort.toggled.connect(self._on_toggle_undistort)
        right.addWidget(self.chk_undistort)

        row_ruler = QHBoxLayout()
        self.lbl_ruler = QLabel("Ruler: klik 2 titik di gambar (pakai skala profil).")
        self.lbl_ruler.setWordWrap(True)
        self.lbl_ruler.setObjectName("muted")
        row_ruler.addWidget(self.lbl_ruler, 1)
        self.btn_clear_ruler = QPushButton("Clear")
        self.btn_clear_ruler.setObjectName("secondary")
        self.btn_clear_ruler.clicked.connect(self.clear_ruler)
        row_ruler.addWidget(self.btn_clear_ruler)
        right.addLayout(row_ruler)

        self.lbl_status = QLabel("Pilih profil, kumpulkan view dari kamera atau foto, lalu jalankan kalibrasi.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setObjectName("muted")
        right.addWidget(self.lbl_status)

        self.table_results = QTableWidget(0, 2)
        self.table_results.setHorizontalHeaderLabels(["Metric", "Value"])
        self.table_results.horizontalHeader().setStretchLastSection(True)
        right.addWidget(self.table_results, 1)

        root.addWidget(panel)

        controller.frame_ready.connect(self._on_frame)
        self.refresh_profiles_list()

    # ── helpers ───────────────────────────────────────────────────
    def _pattern(self):
        return (self.spin_cols.value(), self.spin_rows.value())

    def _square(self):
        return float(self.spin_square.value())

    def _displayed(self):
        return self.file_frame if self.file_frame is not None else self.latest_frame

    def _update_banner(self, p: CalibrationProfile | None):
        if p is None:
            self.lbl_profile_banner.setText("No active calibration profile")
            return
        has_k = "K:✓" if p.camera_matrix is not None else "K:✗"
        has_h = "H:✓" if p.H is not None else "H:✗"
        scale = f" | Scale: {p.scale_mm_per_px:.4f} mm/px" if p.scale_mm_per_px > 0 else ""
        self.lbl_profile_banner.setText(
            f"Active: {p.height_label} @ {p.resolution_w}x{p.resolution_h} [{has_k}, {has_h}]{scale}"
        )

    def _set_results(self, rows: list[tuple[str, str]]):
        self.table_results.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            self.table_results.setItem(r, 0, QTableWidgetItem(k))
            self.table_results.setItem(r, 1, QTableWidgetItem(v))

    def _ensure_profile(self, ref_image) -> CalibrationProfile:
        p = self.controller.active_profile
        if p is not None:
            return p
        h, w = ref_image.shape[:2]
        ht = self.edit_height.text().strip() or "25cm"
        existing = self.controller.calibration.find_profile(ht, w, h)
        if existing is not None:
            self.controller.set_active_profile(existing)
            self._update_banner(existing)
            return existing
        p = self.controller.calibration.new_profile(ht, w, h)
        self.controller.set_active_profile(p)
        self._update_banner(p)
        return p

    # ── profiles ──────────────────────────────────────────────────
    def refresh_profiles_list(self):
        self.combo_profiles.blockSignals(True)
        self.combo_profiles.clear()
        profiles = self.controller.calibration.list_profiles()
        src = self._displayed()
        if src is not None:
            cur_h, cur_w = src.shape[:2]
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
        self.views.clear()
        self._update_views_label()
        self.ruler_points.clear()
        self.controller.set_active_profile(p)
        self.edit_height.setText(p.height_label)
        self.lbl_cur_res.setText(f"{p.resolution_w}×{p.resolution_h}")
        self._update_banner(p)
        rows = []
        if p.scale_mm_per_px > 0:
            rows.append(("Scale", f"{p.scale_mm_per_px:.5f} mm/px ({1.0 / p.scale_mm_per_px:.3f} px/mm)"))
        if p.camera_matrix is not None:
            rows.append(("Intrinsics", f"K, D ada (RMS {p.intrinsic_rms:.4f} px)" if p.intrinsic_rms else "K, D ada"))
        if p.H is not None:
            rows.append(("Planar H", "ada"))
        self._set_results(rows)
        self.lbl_status.setText(f"Profil '{p.height_label}' dimuat.")
        self.chk_undistort.setEnabled(p.camera_matrix is not None)

    def _create_new_profile(self):
        src = self._displayed()
        if src is not None:
            h, w = src.shape[:2]
        else:
            w = int(self.controller.camera_config.get("resolution_w", 3840))
            h = int(self.controller.camera_config.get("resolution_h", 2160))
        ht = self.edit_height.text().strip() or "25cm"
        existing = self.controller.calibration.find_profile(ht, w, h)
        if existing is not None:
            self._load_profile_into_ui(existing)
            self.lbl_status.setText("Profil dengan tinggi dan resolusi ini sudah ada, dimuat.")
            return
        p = self.controller.calibration.new_profile(ht, w, h)
        self.controller.set_active_profile(p)
        self.views.clear()
        self._update_views_label()
        self._update_banner(p)
        self._set_results([])
        self.lbl_status.setText("Profil baru dibuat. Kumpulkan view lalu jalankan kalibrasi.")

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

    # ── image sources ─────────────────────────────────────────────
    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.file_frame is not None or not self.camera.isVisible():
            return
        display = frame.copy()
        if self.undistort_active:
            p = self.controller.active_profile
            if p is not None and p.camera_matrix is not None and p.dist_coeffs is not None:
                try:
                    display = cv2.undistort(
                        display,
                        np.array(p.camera_matrix, dtype=np.float64),
                        np.array(p.dist_coeffs, dtype=np.float64),
                    )
                except Exception:
                    pass
        self.camera.set_frame(display)

    def _panel_status(self, text: str):
        panel = getattr(self.controller, "image_panel", None)
        if panel is not None:
            panel.set_status(text)

    def accept_tree_image(self, image, path: str):
        self.file_frame = image
        self.file_path = path
        self.ruler_points.clear()
        self.camera.set_frame(image)
        self._panel_status(f"Sumber: file {Path(path).name} ({image.shape[1]}x{image.shape[0]})")

    def accept_camera_mode(self):
        self.file_frame = None
        self.file_path = None
        self._panel_status("Sumber: kamera")
        if self.latest_frame is not None:
            self.camera.set_frame(self.latest_frame)

    def on_activated(self):
        self.refresh_profiles_list()

    def _on_toggle_undistort(self, checked):
        self.undistort_active = checked

    # ── views ─────────────────────────────────────────────────────
    def _update_views_label(self, extra: str = ""):
        self.lbl_views.setText(f"Views: {len(self.views)}{extra}")

    def capture_view(self):
        src = self._displayed()
        if src is None:
            QMessageBox.warning(self, "No Image", "Tidak ada gambar: kamera belum jalan dan belum ada foto dipilih.")
            return
        self.views.append(src.copy())
        corners, _used = find_chessboard(src, self._pattern())
        note = f"papan terdeteksi ({len(corners)} sudut)" if corners is not None else "papan TIDAK terdeteksi di view ini"
        self._update_views_label()
        self.lbl_status.setText(f"View {len(self.views)} ditambahkan: {note}.")

    def remove_last_view(self):
        if self.views:
            self.views.pop()
            self._update_views_label()

    def clear_views(self):
        self.views.clear()
        self._update_views_label()

    # ── calibration actions ───────────────────────────────────────
    def run_simple_scale(self):
        if not self.views:
            QMessageBox.warning(self, "No Views", "Kumpulkan minimal 1 view papan dulu (Capture View dari kamera atau foto).")
            return
        # Pool in ONE resolution domain: a view's mm/px belongs to
        # that view's own resolution (a 3072-wide DNG reads ~2x the
        # mm/px of a 6144-wide JPG of the same scene). Each scale is
        # normalised to the first view's resolution before pooling;
        # averaging raw scales across resolutions would produce a
        # number that is wrong for every view.
        ref_h, ref_w = self.views[0].shape[:2]
        rows = []
        normalised = []
        for i, view in enumerate(self.views, 1):
            per = chessboard_scale(view, self._square(), self._pattern())
            vh, vw = view.shape[:2]
            if "scale_mm_per_px" in per:
                norm = per["scale_mm_per_px"] * (vw / float(ref_w))
                normalised.append(norm)
                rows.append((
                    f"View {i} ({vw}x{vh})",
                    f"{per['scale_mm_per_px']:.5f} mm/px"
                    + (f" → {norm:.5f} di {ref_w}x{ref_h}" if vw != ref_w else ""),
                ))
            else:
                rows.append((f"View {i} ({vw}x{vh})", "✗ tidak terdeteksi"))
        if not normalised:
            self._set_results(rows)
            self.lbl_status.setText("Kalibrasi simple gagal: tidak ada view dengan papan terdeteksi.")
            return
        pooled = float(np.median(normalised))
        p = self._ensure_profile(self.views[0])
        p.scale_mm_per_px = pooled
        path = self.controller.calibration.save_profile(p)
        self._update_banner(p)
        rows.append(("Skala gabungan", f"{pooled:.5f} mm/px (median {len(normalised)} view @ {ref_w}x{ref_h})"))
        self._set_results(rows)
        self.lbl_status.setText(
            f"✓ Skala gabungan {pooled:.5f} mm/px dari {len(normalised)} view "
            f"(dinormalkan ke {ref_w}x{ref_h}), disimpan ke profil '{p.height_label}' ({path.name})."
        )

    def run_intrinsics(self):
        if len(self.views) < 5:
            QMessageBox.warning(self, "Views Kurang", "Kalibrasi intrinsik perlu minimal 5 view papan dari sudut dan posisi beragam.")
            return
        result = calibrate_intrinsics(self.views, self._square(), self._pattern())
        if "error" in result:
            self.lbl_status.setText(f"Kalibrasi intrinsik gagal: {result['error']}")
            return
        p = self._ensure_profile(self.views[0])
        p.camera_matrix = np.array(result["camera_matrix"]).tolist()
        p.dist_coeffs = np.array(result["dist_coeffs"]).tolist()
        p.intrinsic_rms = float(result["rms"])
        path = self.controller.calibration.save_profile(p)
        self._update_banner(p)
        self.chk_undistort.setEnabled(True)
        self._set_results([
            ("Views dipakai", str(result["n_views_used"])),
            ("RMS", f"{result['rms']:.4f} px"),
            ("K", "tersimpan di profil"),
            ("D", "tersimpan di profil"),
        ])
        self.lbl_status.setText(
            f"✓ Intrinsik selesai: RMS {result['rms']:.4f} px dari {result['n_views_used']} view, "
            f"disimpan ke profil '{p.height_label}' ({path.name})."
        )

    def run_planar(self):
        src = self._displayed()
        if src is None:
            QMessageBox.warning(self, "No Image", "Tidak ada gambar yang ditampilkan.")
            return
        result = planar_homography(src, self._square(), self._pattern())
        if "error" in result:
            self.lbl_status.setText(f"Planar H gagal: {result['error']}")
            return
        p = self._ensure_profile(src)
        p.H = np.array(result["H"]).tolist()
        p.coordinate_domain = "raw"
        if result["scale_mm_per_px"]:
            p.scale_mm_per_px = float(result["scale_mm_per_px"])
        path = self.controller.calibration.save_profile(p)
        self._update_banner(p)
        self._set_results([
            ("Sudut dipakai", str(result["n_corners"])),
            ("Scale (dari H)", f"{p.scale_mm_per_px:.5f} mm/px" if p.scale_mm_per_px > 0 else "—"),
            ("H", "tersimpan di profil (px -> mm, citra mentah)"),
        ])
        self.lbl_status.setText(
            f"✓ Planar H dihitung dari gambar yang ditampilkan dan disimpan ke profil "
            f"'{p.height_label}' ({path.name})."
        )

    # ── ruler (scale-based) ───────────────────────────────────────
    def _on_image_clicked(self, x: float, y: float):
        self.ruler_points.append((x, y))
        if len(self.ruler_points) > 2:
            self.ruler_points = self.ruler_points[-2:]
        if len(self.ruler_points) == 2:
            (x1, y1), (x2, y2) = self.ruler_points
            dist_px = float(np.hypot(x2 - x1, y2 - y1))
            p = self.controller.active_profile
            if p is not None and p.scale_mm_per_px > 0:
                self.lbl_ruler.setText(
                    f"Ruler: {dist_px:.1f} px x {p.scale_mm_per_px:.5f} mm/px = {dist_px * p.scale_mm_per_px:.3f} mm"
                )
            else:
                self.lbl_ruler.setText(f"Ruler: {dist_px:.1f} px (profil belum punya skala)")

    def clear_ruler(self):
        self.ruler_points.clear()
        self.lbl_ruler.setText("Ruler: klik 2 titik di gambar (pakai skala profil).")
