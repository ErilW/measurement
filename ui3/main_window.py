"""Jendela utama UI 3 tahap.

Struktur mengikuti alur eksperimen:
    Tahap 1 - Kalibrasi
    Tahap 2 - Pengukuran (5 subtahap)
    Tahap 3 - Pengetesan

Memakai ulang AppController lama (kamera + profil aktif) dan seluruh
modul core/ tanpa perubahan.
"""

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.calibration_manager import CalibrationManager
from core.sr_inference import SRInference
from core.storage import Storage
from ui.app_controller import AppController

from ui3.tahap1_kalibrasi import Tahap1Kalibrasi
from ui3.tahap2_pengukuran import Tahap2Pengukuran
from ui3.tahap3_pengetesan import Tahap3Pengetesan


class MainWindow3(QMainWindow):
    """Main window dengan stepper 3 tahap di sisi kiri."""

    def __init__(self, root_dir: Path) -> None:
        super().__init__()
        self.setWindowTitle("Hole Metrology - 3 Tahap")
        self.resize(1280, 800)

        # Layanan bersama (dipakai semua halaman tahap)
        self.controller = AppController(root_dir)
        data_dir = root_dir / "data"
        self.ctx = SimpleNamespace(
            root_dir=root_dir,
            data_dir=data_dir,
            controller=self.controller,
            calibration_manager=CalibrationManager(data_dir),
            sr=SRInference(root_dir / "core" / "models"),
            storage=Storage(data_dir),
        )

        # ── Sidebar ──────────────────────────────────────────────────
        sidebar = QWidget()
        sidebar.setFixedWidth(210)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setAlignment(Qt.AlignmentFlag.AlignTop)

        title = QLabel("ALUR 3 TAHAP")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        side_lay.addWidget(title)

        self.btn_group = QButtonGroup(self)
        self.btn_group.setExclusive(True)
        self.stage_buttons = []
        for idx, label in enumerate(
            ["1  Kalibrasi", "2  Pengukuran", "3  Pengetesan"]
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setMinimumHeight(42)
            btn.clicked.connect(lambda _=False, i=idx: self._switch(i))
            self.btn_group.addButton(btn)
            self.stage_buttons.append(btn)
            side_lay.addWidget(btn)
        self.stage_buttons[0].setChecked(True)

        side_lay.addSpacing(24)
        cam_title = QLabel("KAMERA")
        cam_title.setStyleSheet("font-weight: bold;")
        side_lay.addWidget(cam_title)
        self.btn_cam_start = QPushButton("Jalankan Kamera")
        self.btn_cam_start.clicked.connect(self.controller.start_camera)
        side_lay.addWidget(self.btn_cam_start)
        self.btn_cam_stop = QPushButton("Stop Kamera")
        self.btn_cam_stop.clicked.connect(self.controller.stop_camera)
        side_lay.addWidget(self.btn_cam_stop)

        side_lay.addSpacing(24)
        self.lbl_cam_state = QLabel("Kamera: mati")
        self.lbl_profile = QLabel("Profil aktif: -")
        self.lbl_profile.setWordWrap(True)
        side_lay.addWidget(self.lbl_cam_state)
        side_lay.addWidget(self.lbl_profile)

        # ── Konten ───────────────────────────────────────────────────
        self.stack = QStackedWidget()
        self.page1 = Tahap1Kalibrasi(self.ctx)
        self.page2 = Tahap2Pengukuran(self.ctx)
        self.page3 = Tahap3Pengetesan(self.ctx)
        self.stack.addWidget(self.page1)
        self.stack.addWidget(self.page2)
        self.stack.addWidget(self.page3)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(sidebar)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        # ── Sinyal status ────────────────────────────────────────────
        self.controller.camera_state_changed.connect(self._on_cam_state)
        self._refresh_profile_label()

    # ------------------------------------------------------------------
    def _switch(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        if idx == 0:
            self.page1.refresh_profiles()
        elif idx == 2:
            self.page3.refresh_runs()
        self._refresh_profile_label()

    def _on_cam_state(self, connected: bool) -> None:
        state = "tersambung" if connected else "mati"
        res = self.controller.current_resolution_str()
        self.lbl_cam_state.setText(f"Kamera: {state} {res}".strip())

    def _refresh_profile_label(self) -> None:
        profile = self.controller.get_active_profile()
        if profile is None:
            self.lbl_profile.setText("Profil aktif: -")
        else:
            self.lbl_profile.setText(
                f"Profil aktif: {profile.height_label} "
                f"({profile.resolution_w}x{profile.resolution_h})"
            )

    def closeEvent(self, event) -> None:  # noqa: N802
        self.controller.shutdown()
        super().closeEvent(event)



