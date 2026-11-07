"""
Main application window for the Hole Metrology desktop app.
Clean, modern PySide6 UI with 4 dedicated pages including Camera & Optics Settings.
"""

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QStackedWidget, QComboBox
)
from ui.theme import APP_STYLESHEET
from ui.pages.live_page import LivePage
from ui.pages.register_page import RegisterPage
from ui.pages.calibration_page import CalibrationPage
from ui.pages.camera_page import CameraPage


class MainWindow(QMainWindow):
    RESOLUTIONS = [
        ("4K UHD (3840×2160)", 3840, 2160),
        ("2K QHD (2560×1440)", 2560, 1440),
        ("1080p FHD (1920×1080)", 1920, 1080),
        ("720p HD (1280×720)", 1280, 720),
    ]

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("Hole Metrology — Optical Metrology & Inspection")
        self.resize(1520, 960)
        self.setMinimumSize(1200, 750)
        self.setStyleSheet(APP_STYLESHEET)

        # Root container
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)

        # ── Header bar ──────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(12)

        # Title block
        titles = QVBoxLayout()
        titles.setSpacing(2)
        brand = QLabel("HOLE METROLOGY")
        brand.setObjectName("section")
        brand.setStyleSheet("font-size: 15pt; font-weight: 800; letter-spacing: -0.5px;")
        subtitle = QLabel("High-Precision Optical Dimensional Metrology & Super-Resolution")
        subtitle.setObjectName("muted")
        titles.addWidget(brand)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch(1)

        # Quick resolution dropdown in header
        self.combo_res = QComboBox()
        self.combo_res.setToolTip("Quick Camera Acquisition Resolution")
        for name, w, h in self.RESOLUTIONS:
            self.combo_res.addItem(name, (w, h))
        self.combo_res.currentIndexChanged.connect(self._on_res_changed)
        header.addWidget(self.combo_res)

        # Start / Stop camera button
        self.btn_camera = QPushButton("▶ Start Camera")
        self.btn_camera.setObjectName("primary")
        self.btn_camera.clicked.connect(self._toggle_camera)
        header.addWidget(self.btn_camera)

        # Camera status badge
        self.lbl_status = QLabel("● CAMERA DISCONNECTED")
        self.lbl_status.setObjectName("badge_off")
        header.addWidget(self.lbl_status)

        layout.addLayout(header)

        # ── Navigation bar (4 Dedicated Pages) ───────────────────
        nav = QHBoxLayout()
        nav.setSpacing(10)
        self.nav_buttons = {}
        pages_def = [
            ("live", "Live Inspection"),
            ("register", "Register Plate"),
            ("calibration", "Calibration"),
            ("camera", "⚙ Camera & Focus Settings"),
        ]
        for key, label in pages_def:
            btn = QPushButton(label)
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked=False, k=key: self.show_page(k))
            self.nav_buttons[key] = btn
            nav.addWidget(btn)
        nav.addStretch(1)
        layout.addLayout(nav)

        # ── Main 4 pages stacked widget ────────────────────────
        self.stack = QStackedWidget()
        self.pages = {
            "live": LivePage(controller),
            "register": RegisterPage(controller),
            "calibration": CalibrationPage(controller),
            "camera": CameraPage(controller),
        }
        for page in self.pages.values():
            self.stack.addWidget(page)
        layout.addWidget(self.stack, 1)

        self.setCentralWidget(root)

        # Periodic status refresh
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_status)
        self.timer.start(400)

        # Initial UI synchronization
        self._sync_res_combo()
        self.show_page("live")

    def _sync_res_combo(self):
        req_w = int(self.controller.camera_config.get("resolution_w", 3840))
        req_h = int(self.controller.camera_config.get("resolution_h", 2160))
        for idx in range(self.combo_res.count()):
            w, h = self.combo_res.itemData(idx)
            if w == req_w and h == req_h:
                self.combo_res.blockSignals(True)
                self.combo_res.setCurrentIndex(idx)
                self.combo_res.blockSignals(False)
                break

    def _on_res_changed(self, index):
        w, h = self.combo_res.itemData(index)
        self.controller.camera_config["resolution_w"] = w
        self.controller.camera_config["resolution_h"] = h
        self.controller.save_camera_config()
        if self.controller.camera_connected:
            self.controller.change_resolution(w, h)
        # Sync with camera page dropdown if loaded
        if "camera" in self.pages:
            self.pages["camera"].load_config_to_ui()

    def _toggle_camera(self):
        if self.controller.camera_connected:
            self.controller.stop_camera()
        else:
            self.controller.start_camera()

    def show_page(self, key):
        self.stack.setCurrentWidget(self.pages[key])
        for name, btn in self.nav_buttons.items():
            btn.setChecked(name == key)
        self.pages[key].on_activated()

    def _refresh_status(self):
        connected = self.controller.camera_connected
        act_w = self.controller.actual_width
        act_h = self.controller.actual_height

        if connected:
            self.lbl_status.setText(f"● CAMERA LIVE ({act_w}×{act_h})")
            self.lbl_status.setObjectName("badge_live")
            self.btn_camera.setText("⏹ Stop Camera")
            self.btn_camera.setObjectName("danger")
        else:
            self.lbl_status.setText("● CAMERA DISCONNECTED")
            self.lbl_status.setObjectName("badge_off")
            self.btn_camera.setText("▶ Start Camera")
            self.btn_camera.setObjectName("primary")

        self.lbl_status.style().unpolish(self.lbl_status)
        self.lbl_status.style().polish(self.lbl_status)
        self.btn_camera.style().unpolish(self.btn_camera)
        self.btn_camera.style().polish(self.btn_camera)

    def closeEvent(self, event):
        self.controller.shutdown()
        event.accept()
