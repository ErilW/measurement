import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QLabel, QVBoxLayout, QHBoxLayout, QPushButton,
    QCheckBox, QSlider, QSpinBox, QComboBox, QGridLayout, QGroupBox
)

class CameraSettingsBar(QFrame):
    """
    Expandable camera settings panel located right under the header.
    Provides full control over camera resolution (4K, 2K, 1080p, 720p),
    hardware autofocus toggle, manual focus slider,
    software autofocus search (blur check via Laplacian variance),
    picture properties (brightness, contrast, saturation, exposure, zoom),
    and JSON persistence.
    """
    config_saved = Signal()

    RESOLUTIONS = [
        ("4K UHD (3840 x 2160)", 3840, 2160),
        ("2K QHD (2560 x 1440)", 2560, 1440),
        ("1080p FHD (1920 x 1080)", 1920, 1080),
        ("720p HD (1280 x 720)", 1280, 720),
    ]

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("panel")
        self.setStyleSheet("""
            QFrame#panel {
                background: #ffffff;
                border: 1px solid #d0d5dd;
                border-radius: 10px;
                padding: 6px;
            }
            QGroupBox {
                font-weight: 700;
                font-size: 9pt;
                color: #344054;
                border: 1px solid #eaecf0;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QLabel { font-size: 9pt; color: #475467; }
            QSlider::groove:horizontal {
                height: 6px;
                background: #e4e7ec;
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #175cd3;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #175cd3;
                border: 2px solid #ffffff;
                width: 16px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 8px;
            }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 10, 14, 12)
        main_layout.setSpacing(10)

        # Top row: Section title, Actual hardware resolution, and Close button
        top_row = QHBoxLayout()
        title_lbl = QLabel("CAMERA HARDWARE & LENS CONFIGURATION")
        title_lbl.setStyleSheet("font-weight:700;font-size:10pt;color:#101828;")
        top_row.addWidget(title_lbl)
        top_row.addStretch(1)

        self.lbl_actual_res = QLabel("Actual Resolution: Not Connected")
        self.lbl_actual_res.setStyleSheet("font-weight:600;color:#067647;background:#dcfae6;padding:4px 8px;border-radius:6px;")
        top_row.addWidget(self.lbl_actual_res)

        self.btn_close = QPushButton("✕ Hide Settings")
        self.btn_close.setStyleSheet("background:#f2f4f7;color:#344054;border:1px solid #d0d5dd;font-weight:600;padding:4px 10px;")
        self.btn_close.clicked.connect(self.hide)
        top_row.addWidget(self.btn_close)
        main_layout.addLayout(top_row)

        # Middle Grid: Resolution/ID, Focus, Picture settings
        grid = QHBoxLayout()
        grid.setSpacing(12)

        # 1. Group: Acquisition & Resolution
        grp_acq = QGroupBox("Acquisition")
        acq_layout = QVBoxLayout(grp_acq)
        acq_layout.addWidget(QLabel("Target Resolution:"))
        self.combo_res = QComboBox()
        for name, w, h in self.RESOLUTIONS:
            self.combo_res.addItem(name, (w, h))
        self.combo_res.currentIndexChanged.connect(self._on_resolution_changed)
        acq_layout.addWidget(self.combo_res)

        acq_layout.addWidget(QLabel("Camera Device ID:"))
        self.spin_cam_id = QSpinBox()
        self.spin_cam_id.setRange(0, 10)
        self.spin_cam_id.setValue(int(controller.camera_config.get("camera_id", 0)))
        acq_layout.addWidget(self.spin_cam_id)
        acq_layout.addStretch(1)
        grid.addWidget(grp_acq, 2)

        # 2. Group: Focus Controls (Hardware & Software PID/Sweep)
        grp_focus = QGroupBox("Focus Controls")
        focus_layout = QVBoxLayout(grp_focus)

        focus_top = QHBoxLayout()
        self.chk_autofocus = QCheckBox("Hardware Auto Focus")
        self.chk_autofocus.setChecked(bool(controller.camera_config.get("autofocus", 0)))
        self.chk_autofocus.toggled.connect(self._on_autofocus_toggled)
        focus_top.addWidget(self.chk_autofocus)
        focus_top.addStretch(1)
        focus_layout.addLayout(focus_top)

        lbl_f_row = QHBoxLayout()
        lbl_f_row.addWidget(QLabel("Manual Focus Slider:"))
        self.lbl_focus_val = QLabel("0")
        self.lbl_focus_val.setStyleSheet("font-weight:700;color:#175cd3;")
        lbl_f_row.addStretch(1)
        lbl_f_row.addWidget(self.lbl_focus_val)
        focus_layout.addLayout(lbl_f_row)

        self.slider_focus = QSlider(Qt.Horizontal)
        self.slider_focus.setRange(0, 750)
        self.slider_focus.setValue(int(controller.camera_config.get("focus", 467)))
        self.lbl_focus_val.setText(str(self.slider_focus.value()))
        self.slider_focus.valueChanged.connect(self._on_focus_slider_changed)
        focus_layout.addWidget(self.slider_focus)

        # Software Auto Focus (Search) button
        btn_software_af_row = QHBoxLayout()
        self.btn_software_af = QPushButton("⚡ Auto Focus (Software Search)")
        self.btn_software_af.setStyleSheet("background:#027a48;color:white;font-weight:700;padding:6px 12px;")
        self.btn_software_af.setToolTip("Performs automated sharpness sweep (Laplacian variance) to automatically slide to the sharpest spot without blur.")
        self.btn_software_af.clicked.connect(self._on_run_software_af)
        btn_software_af_row.addWidget(self.btn_software_af)
        focus_layout.addLayout(btn_software_af_row)

        self.lbl_af_status = QLabel("Ready")
        self.lbl_af_status.setStyleSheet("font-size:8pt;color:#667085;")
        focus_layout.addWidget(self.lbl_af_status)
        focus_layout.addStretch(1)
        grid.addWidget(grp_focus, 3)

        # 3. Group: Picture Controls (Brightness, Contrast, Saturation, Exposure, HW Zoom)
        grp_pic = QGroupBox("Picture Adjustments")
        pic_grid = QGridLayout(grp_pic)
        pic_grid.setSpacing(6)

        self.sliders = {}
        props = [
            ("Brightness", cv2.CAP_PROP_BRIGHTNESS, -255, 255, int(controller.camera_config.get("brightness", 0))),
            ("Contrast", cv2.CAP_PROP_CONTRAST, 0, 255, int(controller.camera_config.get("contrast", 32))),
            ("Saturation", cv2.CAP_PROP_SATURATION, 0, 255, int(controller.camera_config.get("saturation", 64))),
            ("Exposure", cv2.CAP_PROP_EXPOSURE, -13, 0, int(controller.camera_config.get("exposure", -5))),
            ("HW Zoom", cv2.CAP_PROP_ZOOM, 0, 10, int(controller.camera_config.get("zoom_hw", 0))),
        ]

        for row, (name, prop_id, min_val, max_val, cur_val) in enumerate(props):
            lbl = QLabel(name)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val)
            slider.setValue(cur_val)
            val_lbl = QLabel(str(cur_val))
            val_lbl.setFixedWidth(32)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            slider.valueChanged.connect(lambda v, pid=prop_id, vl=val_lbl: self._on_picture_slider_changed(pid, v, vl))
            self.sliders[prop_id] = (slider, val_lbl, name.lower().replace(" ", "_"))

            pic_grid.addWidget(lbl, row, 0)
            pic_grid.addWidget(slider, row, 1)
            pic_grid.addWidget(val_lbl, row, 2)

        grid.addWidget(grp_pic, 4)
        main_layout.addLayout(grid)

        # Bottom Bar: Save config, reload config, status
        bottom_bar = QHBoxLayout()
        self.lbl_save_status = QLabel("")
        self.lbl_save_status.setStyleSheet("color:#175cd3;font-weight:600;font-size:9pt;")
        bottom_bar.addWidget(self.lbl_save_status)
        bottom_bar.addStretch(1)

        btn_reload = QPushButton("Reload Config")
        btn_reload.setStyleSheet("background:#f2f4f7;color:#344054;border:1px solid #d0d5dd;font-weight:600;padding:6px 14px;")
        btn_reload.clicked.connect(self.load_config_to_ui)
        bottom_bar.addWidget(btn_reload)

        btn_save = QPushButton("💾 Save Configuration")
        btn_save.setStyleSheet("background:#175cd3;color:white;font-weight:700;padding:6px 18px;")
        btn_save.clicked.connect(self.save_config)
        bottom_bar.addWidget(btn_save)
        main_layout.addLayout(bottom_bar)

        # Connect controller feedback
        controller.camera_info.connect(self._on_camera_info)
        controller.autofocus_step.connect(self._on_af_step)
        controller.autofocus_finished.connect(self._on_af_finished)

        # Initial UI sync
        self.load_config_to_ui()

    def _on_resolution_changed(self, index):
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

    def _on_run_software_af(self):
        # Force hardware autofocus off
        self.chk_autofocus.setChecked(False)
        self.lbl_af_status.setText("Searching optimal focus spot...")
        self.btn_software_af.setEnabled(False)
        self.controller.run_software_autofocus()

    def _on_af_step(self, focus_val, sharpness_score):
        # Move manual slider to illustrate progress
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
        self.controller.camera_config["focus"] = best_focus
        self.lbl_af_status.setText(f"✓ {msg}")
        self.btn_software_af.setEnabled(True)

    def _on_picture_slider_changed(self, prop_id, value, val_label):
        val_label.setText(str(value))
        # Record into config
        for pid, (s, l, key) in self.sliders.items():
            if pid == prop_id:
                self.controller.camera_config[key] = value
                break
        if self.controller.camera_connected:
            self.controller.set_camera_property(prop_id, float(value))

    def _on_camera_info(self, info):
        actual_w = info.get("actual_w", 0)
        actual_h = info.get("actual_h", 0)
        if actual_w > 0 and actual_h > 0:
            self.lbl_actual_res.setText(f"Actual Hardware: {actual_w} x {actual_h} (Real YUY2)")
        else:
            self.lbl_actual_res.setText("Actual Resolution: Disconnected")

    def save_config(self):
        cfg = self.controller.camera_config
        cfg["camera_id"] = self.spin_cam_id.value()
        cfg["autofocus"] = 1 if self.chk_autofocus.isChecked() else 0
        cfg["focus"] = self.slider_focus.value()
        w, h = self.combo_res.currentData()
        cfg["resolution_w"] = w
        cfg["resolution_h"] = h
        for pid, (s, l, key) in self.sliders.items():
            cfg[key] = s.value()

        self.controller.save_camera_config(cfg)
        self.lbl_save_status.setText("✓ Configuration saved to camera_config.json")
        self.config_saved.emit()

    def load_config_to_ui(self):
        cfg = self.controller.camera_config
        # Select matching resolution in combo
        req_w = int(cfg.get("resolution_w", 3840))
        req_h = int(cfg.get("resolution_h", 2160))
        for idx in range(self.combo_res.count()):
            cw, ch = self.combo_res.itemData(idx)
            if cw == req_w and ch == req_h:
                self.combo_res.setCurrentIndex(idx)
                break

        self.spin_cam_id.setValue(int(cfg.get("camera_id", 0)))
        af = bool(cfg.get("autofocus", 0))
        self.chk_autofocus.setChecked(af)
        self.slider_focus.setEnabled(not af)
        self.btn_software_af.setEnabled(not af)

        f_val = int(cfg.get("focus", 467))
        self.slider_focus.setValue(f_val)
        self.lbl_focus_val.setText(str(f_val))

        for pid, (slider, val_lbl, key) in self.sliders.items():
            if key in cfg:
                v = int(cfg[key])
                slider.setValue(v)
                val_lbl.setText(str(v))

        self.lbl_save_status.setText("Loaded from camera_config.json")

