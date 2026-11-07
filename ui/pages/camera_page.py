"""
Camera & Optics Hardware Configuration Page.
Dedicated page with real-time video feed and live parameter adjustment
(Resolution, Hardware/Software Focus, Exposure, Brightness, Contrast, Saturation).
"""

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QFrame, QLabel, QVBoxLayout, QHBoxLayout, QPushButton,
    QCheckBox, QSlider, QSpinBox, QComboBox, QGridLayout, QGroupBox, QMessageBox
)
from ui.widgets.camera_view import CameraView


class CameraPage(QWidget):
    RESOLUTIONS = [
        ("4K UHD (3840×2160)", 3840, 2160),
        ("2K QHD (2560×1440)", 2560, 1440),
        ("1080p FHD (1920×1080)", 1920, 1080),
        ("720p HD (1280×720)", 1280, 720),
    ]

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.latest_frame = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        # ── Left: Real-time Camera Preview Viewport ───────────────
        left = QVBoxLayout()
        left.setSpacing(8)
        self.camera = CameraView("CAMERA HARDWARE REAL-TIME PREVIEW")
        left.addWidget(self.camera, 1)

        # Live telemetry banner under camera
        self.lbl_telemetry = QLabel("Status: Ready | Sharpness Variance: 0.0")
        self.lbl_telemetry.setStyleSheet(
            "font-size:9.5pt;font-weight:700;color:#1D4ED8;background:#EFF6FF;padding:6px 12px;border-radius:6px;"
        )
        left.addWidget(self.lbl_telemetry)

        root.addLayout(left, 7)

        # ── Right: Control Panel ──────────────────────────────────
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(16, 14, 16, 14)
        right.setSpacing(10)

        title = QLabel("CAMERA & OPTICS SETTINGS")
        title.setObjectName("section")
        right.addWidget(title)

        # Group 1: Acquisition & Device Selection
        grp_acq = QGroupBox("Acquisition")
        acq_layout = QGridLayout(grp_acq)
        acq_layout.setSpacing(8)

        acq_layout.addWidget(QLabel("Target Resolution:"), 0, 0)
        self.combo_res = QComboBox()
        for name, w, h in self.RESOLUTIONS:
            self.combo_res.addItem(name, (w, h))
        self.combo_res.currentIndexChanged.connect(self._on_res_changed)
        acq_layout.addWidget(self.combo_res, 0, 1)

        acq_layout.addWidget(QLabel("Device Index (ID):"), 1, 0)
        self.spin_cam_id = QSpinBox()
        self.spin_cam_id.setRange(0, 10)
        self.spin_cam_id.setValue(int(controller.camera_config.get("camera_id", 0)))
        acq_layout.addWidget(self.spin_cam_id, 1, 1)

        right.addWidget(grp_acq)

        # Group 2: Focus Controls & Software Search
        grp_focus = QGroupBox("Focus Controls")
        focus_layout = QVBoxLayout(grp_focus)
        focus_layout.setSpacing(8)

        self.chk_autofocus = QCheckBox("Hardware AutoFocus")
        self.chk_autofocus.setChecked(bool(controller.camera_config.get("autofocus", 0)))
        self.chk_autofocus.toggled.connect(self._on_autofocus_toggled)
        focus_layout.addWidget(self.chk_autofocus)

        row_f = QHBoxLayout()
        row_f.addWidget(QLabel("Manual Focus Slider:"))
        self.lbl_focus_val = QLabel("467")
        self.lbl_focus_val.setStyleSheet("font-weight:700;color:#1D4ED8;")
        row_f.addStretch(1)
        row_f.addWidget(self.lbl_focus_val)
        focus_layout.addLayout(row_f)

        self.slider_focus = QSlider(Qt.Horizontal)
        self.slider_focus.setRange(0, 750)
        self.slider_focus.setValue(int(controller.camera_config.get("focus", 467)))
        self.lbl_focus_val.setText(str(self.slider_focus.value()))
        self.slider_focus.valueChanged.connect(self._on_focus_slider_changed)
        focus_layout.addWidget(self.slider_focus)

        self.btn_software_af = QPushButton("⚡ Auto Focus (Software Sharpness Search)")
        self.btn_software_af.setObjectName("primary")
        self.btn_software_af.setStyleSheet("background-color: #027A48; color: white; font-weight:700; padding:8px;")
        self.btn_software_af.clicked.connect(self._on_run_software_af)
        focus_layout.addWidget(self.btn_software_af)

        self.lbl_af_status = QLabel("Ready")
        self.lbl_af_status.setStyleSheet("font-size:8.5pt;color:#64748B;")
        focus_layout.addWidget(self.lbl_af_status)

        right.addWidget(grp_focus)

        # Group 3: Picture Controls (Brightness, Contrast, Saturation, Exposure)
        grp_pic = QGroupBox("Sensor & Exposure Adjustments")
        pic_grid = QGridLayout(grp_pic)
        pic_grid.setSpacing(6)

        self.sliders = {}
        props = [
            ("Brightness", cv2.CAP_PROP_BRIGHTNESS, -255, 255, int(controller.camera_config.get("brightness", 0))),
            ("Contrast", cv2.CAP_PROP_CONTRAST, 0, 255, int(controller.camera_config.get("contrast", 130))),
            ("Saturation", cv2.CAP_PROP_SATURATION, 0, 255, int(controller.camera_config.get("saturation", 0))),
            ("Exposure", cv2.CAP_PROP_EXPOSURE, -13, 0, int(controller.camera_config.get("exposure", -4))),
        ]

        for row, (name, prop_id, min_val, max_val, cur_val) in enumerate(props):
            lbl = QLabel(name)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(cur_val)
            val_lbl = QLabel(str(cur_val))
            val_lbl.setFixedWidth(36)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(lambda v, pid=prop_id, vl=val_lbl: self._on_picture_slider_changed(pid, v, vl))
            self.sliders[prop_id] = (slider, val_lbl, name.lower())

            pic_grid.addWidget(lbl, row, 0)
            pic_grid.addWidget(slider, row, 1)
            pic_grid.addWidget(val_lbl, row, 2)

        right.addWidget(grp_pic)

        # Action Buttons: Save & Reload
        btn_box = QHBoxLayout()
        self.btn_reload = QPushButton("Reload Config")
        self.btn_reload.setObjectName("secondary")
        self.btn_reload.clicked.connect(self.load_config_to_ui)
        btn_box.addWidget(self.btn_reload)

        self.btn_save = QPushButton("💾 Save Configuration")
        self.btn_save.setObjectName("primary")
        self.btn_save.clicked.connect(self.save_config)
        btn_box.addWidget(self.btn_save)

        right.addLayout(btn_box)
        right.addStretch(1)

        root.addWidget(panel, 3)

        # Connect controller signals
        controller.frame_ready.connect(self._on_frame)
        controller.autofocus_step.connect(self._on_af_step)
        controller.autofocus_finished.connect(self._on_af_finished)

        self.load_config_to_ui()

    def _on_frame(self, frame, timestamp):
        self.latest_frame = frame.copy()
        if self.isVisible():
            self.camera.set_frame(frame)
            # Compute live sharpness on center region
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            roi = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
            sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())
            self.lbl_telemetry.setText(f"Live Frame: {w}×{h} px | Real-time Sharpness Variance: {sharpness:.1f}")

    def _on_res_changed(self, index):
        w, h = self.combo_res.itemData(index)
        self.controller.camera_config["resolution_w"] = w
        self.controller.camera_config["resolution_h"] = h
        if self.controller.camera_connected:
            self.controller.change_resolution(w, h)

    def _on_autofocus_toggled(self, checked):
        val = 1.0 if checked else 0.0
        self.controller.camera_config["autofocus"] = int(val)
        self.slider_focus.setEnabled(not checked)
        self.btn_software_af.setEnabled(not checked)
        if self.controller.camera_connected:
            self.controller.set_camera_property(cv2.CAP_PROP_AUTOFOCUS, val)

    def _on_focus_slider_changed(self, value):
        self.lbl_focus_val.setText(str(value))
        self.controller.camera_config["focus"] = value
        if self.controller.camera_connected and not self.chk_autofocus.isChecked():
            self.controller.set_camera_property(cv2.CAP_PROP_FOCUS, float(value))

    def _on_picture_slider_changed(self, prop_id, value, val_label):
        val_label.setText(str(value))
        _slider, _lbl, key_name = self.sliders[prop_id]
        self.controller.camera_config[key_name] = value
        if self.controller.camera_connected:
            self.controller.set_camera_property(prop_id, float(value))

    def _on_run_software_af(self):
        self.chk_autofocus.setChecked(False)
        self.lbl_af_status.setText("Scanning focus curve for maximum sharpness...")
        self.btn_software_af.setEnabled(False)
        self.controller.run_software_autofocus()

    def _on_af_step(self, focus_val, sharpness_score):
        self.slider_focus.blockSignals(True)
        self.slider_focus.setValue(focus_val)
        self.slider_focus.blockSignals(False)
        self.lbl_focus_val.setText(str(focus_val))
        self.lbl_af_status.setText(f"Scanning: Focus={focus_val} | Sharpness={sharpness_score:.1f}")

    def _on_af_finished(self, best_focus, best_score, msg):
        self.slider_focus.blockSignals(True)
        self.slider_focus.setValue(best_focus)
        self.slider_focus.blockSignals(False)
        self.lbl_focus_val.setText(str(best_focus))
        self.lbl_af_status.setText(f"✓ {msg} (Focus={best_focus}, Variance={best_score:.1f})")
        self.btn_software_af.setEnabled(True)

    def load_config_to_ui(self):
        cfg = self.controller.camera_config
        req_w = int(cfg.get("resolution_w", 3840))
        req_h = int(cfg.get("resolution_h", 2160))
        for idx in range(self.combo_res.count()):
            w, h = self.combo_res.itemData(idx)
            if w == req_w and h == req_h:
                self.combo_res.blockSignals(True)
                self.combo_res.setCurrentIndex(idx)
                self.combo_res.blockSignals(False)
                break

        self.spin_cam_id.setValue(int(cfg.get("camera_id", 0)))
        af = bool(cfg.get("autofocus", 0))
        self.chk_autofocus.setChecked(af)
        self.slider_focus.setEnabled(not af)
        self.btn_software_af.setEnabled(not af)

        f_val = int(cfg.get("focus", 467))
        self.slider_focus.setValue(f_val)
        self.lbl_focus_val.setText(str(f_val))

        for prop_id, (slider, val_lbl, key_name) in self.sliders.items():
            val = int(cfg.get(key_name, slider.value()))
            slider.setValue(val)
            val_lbl.setText(str(val))

    def save_config(self):
        w, h = self.combo_res.itemData(self.combo_res.currentIndex())
        cfg = {
            "camera_id": self.spin_cam_id.value(),
            "resolution_w": w,
            "resolution_h": h,
            "autofocus": 1 if self.chk_autofocus.isChecked() else 0,
            "focus": self.slider_focus.value(),
            "brightness": self.sliders[cv2.CAP_PROP_BRIGHTNESS][0].value(),
            "contrast": self.sliders[cv2.CAP_PROP_CONTRAST][0].value(),
            "saturation": self.sliders[cv2.CAP_PROP_SATURATION][0].value(),
            "exposure": self.sliders[cv2.CAP_PROP_EXPOSURE][0].value(),
        }
        self.controller.save_camera_config(cfg)
        QMessageBox.information(self, "Settings Saved", "✓ Camera hardware configuration saved to camera_config.json")

    def on_activated(self):
        self.load_config_to_ui()

