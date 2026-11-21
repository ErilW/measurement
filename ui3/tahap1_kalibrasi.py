"""Tahap 1 - Kalibrasi.

Isi tahap ini:
- Daftar profil kalibrasi (K, D, H) dari CalibrationManager.
- Aktivasi / hapus profil.
- Kalibrasi planar cepat dari satu citra papan ChArUco
  (PlanarCalibration: deteksi sudut -> homografi -> profil baru).

Kalibrasi intrinsik multi-frame tetap memakai halaman kalibrasi lama;
halaman ini hanya menampilkan status file intrinsiknya.
"""

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from planar_calibration import PlanarCalibration

SQUARE_MM = 35.0
MARKER_MM = 20.0
PATTERN = (5, 7)  # cols, rows - papan ChArUco 5x7, DICT_6X6_250


class Tahap1Kalibrasi(QWidget):
    def __init__(self, ctx) -> None:
        super().__init__()
        self.ctx = ctx
        self.manager = ctx.calibration_manager
        self._profiles = []

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Tahap 1 - Kalibrasi</b>"))

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Label", "Resolusi", "Skala mm/px", "RMSE planar", "Inlier", "Dibuat"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._show_selected_H)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.btn_activate = QPushButton("Aktifkan Profil")
        self.btn_activate.clicked.connect(self._activate)
        self.btn_delete = QPushButton("Hapus Profil")
        self.btn_delete.clicked.connect(self._delete)
        self.btn_planar = QPushButton("Kalibrasi Planar dari Citra Papan...")
        self.btn_planar.clicked.connect(self._planar_from_image)
        self.btn_refresh = QPushButton("Segarkan")
        self.btn_refresh.clicked.connect(self.refresh_profiles)
        for b in (self.btn_activate, self.btn_delete, self.btn_planar, self.btn_refresh):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        self.lbl_intrinsic = QLabel()
        lay.addWidget(self.lbl_intrinsic)

        self.txt_H = QTextEdit()
        self.txt_H.setReadOnly(True)
        self.txt_H.setMaximumHeight(110)
        self.txt_H.setPlaceholderText("Matriks H profil terpilih tampil di sini.")
        lay.addWidget(self.txt_H)

        self.refresh_profiles()

    # ------------------------------------------------------------------
    def refresh_profiles(self) -> None:
        self._profiles = self.manager.list_profiles()
        self.table.setRowCount(len(self._profiles))
        for r, p in enumerate(self._profiles):
            values = [
                p.height_label,
                f"{p.resolution_w}x{p.resolution_h}",
                f"{p.scale_mm_per_px:.5f}" if p.scale_mm_per_px else "-",
                f"{p.planar_fit_rmse:.4f}" if p.planar_fit_rmse else "-",
                f"{p.planar_inliers}/{p.planar_total}" if p.planar_total else "-",
                p.created_at,
            ]
            for c, v in enumerate(values):
                self.table.setItem(r, c, QTableWidgetItem(str(v)))
        intrinsic_path = self.ctx.root_dir / "camera_intrinsic_calibration.json"
        state = "ada" if intrinsic_path.exists() else "belum ada"
        self.lbl_intrinsic.setText(
            f"File kalibrasi intrinsik (K, D): {state} "
            f"({intrinsic_path.name}). Kalibrasi intrinsik multi-frame "
            "dilakukan lewat halaman kalibrasi lama."
        )

    def _selected_profile(self):
        row = self.table.currentRow()
        if 0 <= row < len(self._profiles):
            return self._profiles[row]
        return None

    def _show_selected_H(self) -> None:
        p = self._selected_profile()
        if p is None or not p.H:
            self.txt_H.clear()
            return
        H = np.array(p.H, dtype=float)
        self.txt_H.setPlainText(
            "H (piksel -> mm):\n" + np.array2string(H, precision=5, suppress_small=True)
        )

    def _activate(self) -> None:
        p = self._selected_profile()
        if p is None:
            QMessageBox.information(self, "Profil", "Pilih profil dulu di tabel.")
            return
        self.ctx.controller.set_active_profile(p)
        QMessageBox.information(
            self, "Profil", f"Profil '{p.height_label}' sekarang aktif."
        )

    def _delete(self) -> None:
        p = self._selected_profile()
        if p is None:
            return
        ans = QMessageBox.question(
            self, "Hapus Profil", f"Hapus profil '{p.height_label}'?"
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.manager.delete_profile(p.profile_id)
            self.refresh_profiles()

    # ------------------------------------------------------------------
    def _planar_from_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Pilih citra papan ChArUco", "",
            "Citra (*.png *.jpg *.jpeg *.bmp)",
        )
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Kalibrasi", "Citra tidak bisa dibaca.")
            return

        # Konsisten dengan kontrak aplikasi lama: H harus berdomain
        # "undistorted". Bila K/D intrinsik tersedia, citra papan
        # di-undistort dulu dan K/D ikut disimpan ke profil.
        K = D = None
        intrinsic_path = self.ctx.root_dir / "camera_intrinsic_calibration.json"
        if intrinsic_path.exists():
            try:
                import json as _json

                data = _json.loads(intrinsic_path.read_text(encoding="utf-8"))
                K = np.array(data["camera_matrix"], dtype=np.float64)
                D = np.array(data["dist_coeffs"], dtype=np.float64)
            except (ValueError, KeyError):
                K = D = None
        work = cv2.undistort(image, K, D) if K is not None else image
        domain = "undistorted" if K is not None else "raw_pixel"

        cal = PlanarCalibration(
            square_size_mm=SQUARE_MM, marker_size_mm=MARKER_MM,
            pattern_size=PATTERN,
        )
        corners, ids = cal.detect_pattern(work)
        if corners is None:
            QMessageBox.warning(
                self, "Kalibrasi",
                "Pola ChArUco tidak terdeteksi di citra ini.",
            )
            return
        H, _status = cal.calculate_homography(corners, ids)
        if H is None:
            QMessageBox.warning(self, "Kalibrasi", "Homografi gagal dihitung.")
            return
        fit_rmse = 0.0
        try:
            metrics = cal.validate_calibration(corners, ids)
            fit_rmse = float(metrics.get("fit_rmse_mm", 0.0))
        except Exception:
            fit_rmse = 0.0

        label, ok = QInputDialog.getText(
            self, "Label Profil", "Label tinggi kerja (mis. 25cm):", text="25cm"
        )
        if not ok or not label.strip():
            return

        h_img, w_img = image.shape[:2]
        profile = self.manager.new_profile(label.strip(), w_img, h_img)
        profile.H = np.asarray(H, dtype=float).tolist()
        profile.H_inv = np.linalg.inv(np.asarray(H, dtype=float)).tolist()
        profile.coordinate_domain = domain
        if K is not None:
            profile.camera_matrix = K.tolist()
            profile.dist_coeffs = D.ravel().tolist()
        profile.planar_fit_rmse = fit_rmse
        profile.planar_inliers = int(cal.number_final_inliers)
        profile.planar_total = int(cal.number_detected_corners)
        # Skala dari H di area tengah citra (pola calibration_page lama)
        pa = cv2.perspectiveTransform(
            np.array([[[100.0, 100.0]]], dtype=np.float32),
            np.asarray(H, dtype=np.float32),
        )[0][0]
        pb = cv2.perspectiveTransform(
            np.array([[[200.0, 100.0]]], dtype=np.float32),
            np.asarray(H, dtype=np.float32),
        )[0][0]
        profile.scale_mm_per_px = float(np.hypot(*(pb - pa)) / 100.0)
        profile.notes = f"Kalibrasi planar UI3 dari {path} (domain {domain})"
        self.manager.save_profile(profile)
        self.ctx.controller.set_active_profile(profile)
        self.refresh_profiles()
        QMessageBox.information(
            self, "Kalibrasi",
            f"Profil '{label}' tersimpan dan aktif. "
            f"Inlier {profile.planar_inliers}/{profile.planar_total}, "
            f"skala ~{profile.scale_mm_per_px:.5f} mm/px.",
        )
