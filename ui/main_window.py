"""
Main application window for the Hole Metrology desktop app.
Clean, modern PySide6 UI with 4 dedicated pages including Camera & Optics Settings.
"""

import cv2
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QStackedWidget, QComboBox,
    QLineEdit, QFileDialog, QMessageBox
)
from ui.theme import APP_STYLESHEET
from ui.pages.live_page import LivePage
from ui.pages.register_page import RegisterPage
from ui.pages.calibration_page import CalibrationPage
from ui.pages.camera_page import CameraPage
from ui.widgets.image_tree_panel import ImageTreePanel
from ui.widgets.user_sidebar_panel import UserSidebarPanel
from ui.widgets.inspection_settings_dialog import InspectionSettingsDialog
from core.image_io import load_image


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
        self.subtitle = QLabel("Optical Hole Quality Inspection")
        self.subtitle.setObjectName("muted")
        titles.addWidget(brand)
        titles.addWidget(self.subtitle)
        header.addLayout(titles)
        header.addStretch(1)

        # Capture path & quick capture toolbar
        default_captures_dir = str(self.controller.root_dir / "data" / "captures")
        self.edit_save_path = QLineEdit(default_captures_dir)
        self.edit_save_path.setPlaceholderText("Path folder penyimpanan capture...")
        self.edit_save_path.setToolTip("Path folder penyimpanan capture")
        self.edit_save_path.setMinimumWidth(220)
        header.addWidget(self.edit_save_path)

        self.btn_browse_path = QPushButton("📁")
        self.btn_browse_path.setObjectName("secondary")
        self.btn_browse_path.setToolTip("Pilih folder penyimpanan capture")
        self.btn_browse_path.clicked.connect(self._browse_save_path)
        header.addWidget(self.btn_browse_path)

        self.btn_capture = QPushButton("📷 Capture")
        self.btn_capture.setObjectName("secondary")
        self.btn_capture.setToolTip("Capture frame dan langsung simpan ke folder tujuan")
        self.btn_capture.setStyleSheet("QPushButton#secondary { font-weight: 700; color: #1D4ED8; }")
        self.btn_capture.clicked.connect(self._capture_frame)
        header.addWidget(self.btn_capture)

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

        # Settings popup button (SR Model + Edge Fitting / MIC Family)
        self.btn_settings = QPushButton("⚙ Settings")
        self.btn_settings.setObjectName("secondary")
        self.btn_settings.setToolTip("Pilih Model Super-Resolution, Metode Tepi/MIC, dan Toleransi")
        self.btn_settings.clicked.connect(self._open_inspection_settings)
        header.addWidget(self.btn_settings)

        # User Mode <-> Research Mode toggle (shortcut: Ctrl+Shift+R)
        self.btn_mode_toggle = QPushButton("👤 User Mode")
        self.btn_mode_toggle.setObjectName("secondary")
        self.btn_mode_toggle.setToolTip("Switch between User Mode and Research Mode (Ctrl+Shift+R)")
        self.btn_mode_toggle.clicked.connect(self.controller.toggle_ui_mode)
        header.addWidget(self.btn_mode_toggle)

        self.shortcut_mode = QShortcut(QKeySequence("Ctrl+Shift+R"), self)
        self.shortcut_mode.activated.connect(self.controller.toggle_ui_mode)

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

        # ── Left sidebar stack: User Mode (split cards) vs Research Mode (folder tree) ──
        self.left_stack = QStackedWidget()
        self.left_stack.setFixedWidth(250)

        self.user_sidebar = UserSidebarPanel(self)
        self.user_sidebar.plate_selected.connect(self._on_sidebar_plate_selected)
        self.user_sidebar.calibration_selected.connect(self._on_sidebar_calib_selected)
        self.left_stack.addWidget(self.user_sidebar)

        self.image_panel = ImageTreePanel(self, show_camera_button=True)
        controller.image_panel = self.image_panel
        self.image_panel.image_picked.connect(self._dispatch_tree_image)
        self.image_panel.camera_mode_requested.connect(self._dispatch_camera_mode)
        self.image_panel.folder_loaded.connect(
            lambda folder: self.controller.save_session_state(last_image_folder=folder)
        )
        self.left_stack.addWidget(self.image_panel)

        # Auto-load last image folder (or data/captures) so tree is ready immediately
        default_folder = (
            self.controller.session_state.get("last_image_folder")
            or str(self.controller.data_dir / "captures")
        )
        self.image_panel.load_folder(default_folder)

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
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self.left_stack)
        body.addWidget(self.stack, 1)
        layout.addLayout(body, 1)

        self.setCentralWidget(root)

        # Periodic status refresh
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_status)
        self.timer.start(400)

        # Initial UI synchronization
        self._sync_res_combo()
        self.controller.ui_mode_changed.connect(self._apply_ui_mode)
        self.controller.registration_changed.connect(lambda *_: self._refresh_user_sidebar())
        self.controller.active_profile_changed.connect(lambda *_: self._refresh_user_sidebar())
        self.controller.calibrations_list_changed.connect(self._refresh_user_sidebar)
        self._refresh_user_sidebar()
        self._apply_ui_mode(self.controller.ui_mode)
        self.show_page("live")

    def _refresh_user_sidebar(self):
        regs = self.controller.list_registrations()
        active_reg = (
            str(self.controller.active_registration_path)
            if self.controller.active_registration_path else None
        )
        self.user_sidebar.refresh_plates(regs, active_reg)

        profiles = self.controller.calibration.list_profiles()
        active_pid = (
            self.controller.active_profile.profile_id
            if self.controller.active_profile else None
        )
        self.user_sidebar.refresh_calibrations(profiles, active_pid)

    def _on_sidebar_plate_selected(self, path_str: str):
        try:
            self.controller.load_registration_file(path_str)
        except Exception as exc:
            QMessageBox.warning(self, "Load Plate Error", str(exc))

    def _on_sidebar_calib_selected(self, profile_id: str):
        prof = self.controller.calibration.load_profile(profile_id)
        if prof is not None:
            self.controller.set_active_profile(prof)

    def _open_inspection_settings(self):
        dlg = InspectionSettingsDialog(self.controller, self.pages["live"], self)
        dlg.exec()

    def _apply_ui_mode(self, mode: str):
        is_res = (mode == "research")
        self.left_stack.setCurrentWidget(self.image_panel if is_res else self.user_sidebar)
        self.edit_save_path.setVisible(is_res)
        self.btn_browse_path.setVisible(is_res)
        self.btn_capture.setVisible(is_res)
        self.combo_res.setVisible(is_res)
        if is_res:
            self.subtitle.setText("High-Precision Optical Dimensional Metrology & Super-Resolution")
            self.btn_mode_toggle.setText("🔬 Research Mode")
            self.btn_mode_toggle.setStyleSheet(
                "QPushButton#secondary { font-weight: 700; color: #7C3AED; border-color: #C4B5FD; background: #F5F3FF; }"
            )
        else:
            self.subtitle.setText("Optical Hole Quality Inspection")
            self.btn_mode_toggle.setText("👤 User Mode")
            self.btn_mode_toggle.setStyleSheet(
                "QPushButton#secondary { font-weight: 700; color: #0F172A; }"
            )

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

    def _dispatch_tree_image(self, path):
        image = load_image(path)
        page = self.stack.currentWidget()
        if image is None:
            self.image_panel.set_status(f"Gagal membaca: {path}")
            return
        if hasattr(page, "accept_tree_image"):
            page.accept_tree_image(image, path)

    def _dispatch_camera_mode(self):
        page = self.stack.currentWidget()
        if hasattr(page, "accept_camera_mode"):
            page.accept_camera_mode()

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

    def _browse_save_path(self):
        curr_path = self.edit_save_path.text().strip() or str(self.controller.root_dir / "data" / "captures")
        folder = QFileDialog.getExistingDirectory(self, "Pilih Folder Penyimpanan Capture", curr_path)
        if folder:
            self.edit_save_path.setText(folder)

    def _capture_frame(self):
        # Ambil frame terbaru dari controller
        frame = self.controller.latest_frame
        if frame is None:
            # Fallback ke page yang mungkin menyimpan frame
            for p in self.pages.values():
                if hasattr(p, "latest_frame") and p.latest_frame is not None:
                    frame = p.latest_frame
                    break

        if frame is None:
            QMessageBox.warning(self, "Capture Gagal", "Kamera belum aktif atau belum ada frame yang diterima.")
            return

        save_dir_str = self.edit_save_path.text().strip()
        if not save_dir_str:
            save_dir_str = str(self.controller.root_dir / "data" / "captures")
            self.edit_save_path.setText(save_dir_str)

        save_dir = Path(save_dir_str)
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(self, "Error Path", f"Gagal membuat folder penyimpanan:\n{e}")
            return

        h, w = frame.shape[:2]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"capture_{w}x{h}_{timestamp}.png"
        filepath = save_dir / filename

        success = cv2.imwrite(str(filepath), frame)
        if success:
            QMessageBox.information(
                self,
                "Capture Berhasil",
                f"Foto berhasil disimpan:\nNama: {filename}\nPath: {filepath}\nResolusi: {w}×{h}"
            )
        else:
            QMessageBox.critical(self, "Error Simpan", f"Gagal menyimpan gambar ke:\n{filepath}")

    def closeEvent(self, event):
        self.controller.shutdown()
        event.accept()
