"""Popup Settings dialog for User Mode.

Lets the user/developer clearly choose:
- Super-Resolution model (RAW, Bicubic, EDSR, SwinIR, RCAN, HAT, Real-ESRGAN, custom .pt)
- Edge / Circle Fitting or MIC-family measurement method (unambiguous labels)
- Default inspection tolerance (mm)
"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QComboBox,
    QDoubleSpinBox,
    QPushButton,
    QGroupBox,
    QDialogButtonBox,
)

from core.stage4_battery import BATTERY_METHODS


METHOD_DESCRIPTIONS = {
    "LS_KONTUR": "LS_KONTUR — Edge Fitting: Least-Squares Kontur (Otsu + Fit Lingkaran)",
    "RANSAC": "RANSAC — Edge Fitting: RANSAC Robust Circle Fit",
    "CANNY_LS": "CANNY_LS — Edge Fitting: Canny Edge + Least-Squares",
    "CANNY_RANSAC": "CANNY_RANSAC — Edge Fitting: Canny Edge + RANSAC",
    "HOUGH": "HOUGH — Edge Fitting: Hough Circle Transform",
    "ZERNIKE_LS": "ZERNIKE_LS — Edge Fitting: Zernike Moment Subpixel + LS",
    "SPLINE_RANSAC": "SPLINE_RANSAC — Edge Fitting: Cubic Spline Subpixel + RANSAC",
    "MIC": "MIC — MIC Family: Maximum Inscribed Circle (Ukuran Fungsional Dalam)",
    "MCC": "MCC — MIC Family: Minimum Circumscribed Circle (Ukuran Fungsional Luar)",
    "MIC (ukuran fungsional)": "MIC (ukuran fungsional) — Legacy MIC",
    "Fit LS (kontur)": "Fit LS (kontur) — Legacy Otsu + Least-Squares",
}


class InspectionSettingsDialog(QDialog):
    """Popup dialog to configure SR model, Edge/MIC method, and tolerance."""

    def __init__(self, controller, live_page, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.live_page = live_page
        self.setWindowTitle("Pengaturan Inspeksi (SR & Metode Tepi / MIC)")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # ── 1. Super-Resolution Model ─────────────────────────────
        grp_sr = QGroupBox("Model Super-Resolution")
        sr_lay = QFormLayout(grp_sr)
        sr_lay.setSpacing(8)

        self.combo_model = QComboBox()
        models = self.controller.sr.get_all_model_names()
        self.combo_model.addItems(models)
        cur_model = self.live_page.combo_model.currentText()
        idx_m = self.combo_model.findText(cur_model)
        if idx_m >= 0:
            self.combo_model.setCurrentIndex(idx_m)
        sr_lay.addRow("Model Aktif:", self.combo_model)

        lbl_sr_hint = QLabel(
            "RAW = tanpa upscaling; Bicubic = interpolasi standar; "
            "EDSR/SwinIR/RCAN/HAT/Real-ESRGAN = model AI Super-Resolution."
        )
        lbl_sr_hint.setWordWrap(True)
        lbl_sr_hint.setStyleSheet("color: #64748B; font-size: 8.5pt;")
        sr_lay.addRow("", lbl_sr_hint)
        layout.addWidget(grp_sr)

        # ── 2. Edge Fitting & MIC Family ──────────────────────────
        grp_met = QGroupBox("Metode Pemilih Tepi (Edge Fitting & MIC Family)")
        met_lay = QFormLayout(grp_met)
        met_lay.setSpacing(8)

        self.combo_method = QComboBox()
        all_methods = list(BATTERY_METHODS) + ["MIC (ukuran fungsional)", "Fit LS (kontur)"]
        for key in all_methods:
            self.combo_method.addItem(METHOD_DESCRIPTIONS.get(key, key), key)
        cur_method = self.live_page.combo_method.currentText()
        idx_met = self.combo_method.findData(cur_method)
        if idx_met >= 0:
            self.combo_method.setCurrentIndex(idx_met)
        met_lay.addRow("Metode Ukur:", self.combo_method)

        lbl_met_hint = QLabel(
            "Edge Fitting (LS_KONTUR, RANSAC, CANNY_*, HOUGH, ZERNIKE_LS, SPLINE_RANSAC) "
            "menghitung diameter dari fitting tepi lubang. "
            "MIC Family (MIC / MCC) menghitung diameter fungsional lingkaran terbesar/terkecil."
        )
        lbl_met_hint.setWordWrap(True)
        lbl_met_hint.setStyleSheet("color: #64748B; font-size: 8.5pt;")
        met_lay.addRow("", lbl_met_hint)
        layout.addWidget(grp_met)

        # ── 3. Tolerance ──────────────────────────────────────────
        grp_tol = QGroupBox("Toleransi QC")
        tol_lay = QFormLayout(grp_tol)
        self.spin_tol = QDoubleSpinBox()
        self.spin_tol.setRange(0.001, 5.0)
        self.spin_tol.setDecimals(3)
        self.spin_tol.setSuffix(" mm")
        self.spin_tol.setValue(self.live_page.spin_tolerance.value())
        tol_lay.addRow("Toleransi (±):", self.spin_tol)
        layout.addWidget(grp_tol)

        # ── Buttons ───────────────────────────────────────────────
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Simpan & Terapkan")
        buttons.button(QDialogButtonBox.Cancel).setText("Batal")
        buttons.accepted.connect(self._apply_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _apply_and_accept(self) -> None:
        model = self.combo_model.currentText()
        method = self.combo_method.currentData()
        tol = self.spin_tol.value()
        self.live_page.apply_inspection_settings(model, method, tol)
        self.accept()
