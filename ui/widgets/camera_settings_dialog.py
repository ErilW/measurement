"""Camera hardware settings dialog for acquisition, focus, and picture controls."""

import cv2  # noqa: F401 – used for CAP_PROP constants by callers
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QSpinBox, QComboBox, QGroupBox, QGridLayout, QCheckBox,
)


class CameraSettingsDialog(QDialog):
    """Modal dialog exposing camera hardware settings.

    Emits :pyqt:`config_changed` with a configuration dict when the user
    clicks *Save Configuration*.
    """

    config_changed = Signal(dict)

    RESOLUTIONS: list[tuple[str, int, int]] = [
        ("4K UHD (3840\u00d72160)", 3840, 2160),
        ("2K QHD (2560\u00d71440)", 2560, 1440),
        ("1080p FHD (1920\u00d71080)", 1920, 1080),
        ("720p HD (1280\u00d7720)", 1280, 720),
    ]

    def __init__(self, current_config: dict, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Camera Settings")
        self.setMinimumWidth(520)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setSpacing(12)

        # ── Acquisition ──────────────────────────────────────────────
        acq_group = QGroupBox("Acquisition")
        acq_layout = QGridLayout(acq_group)

        acq_layout.addWidget(QLabel("Resolution:"), 0, 0)
        self._resolution_combo = QComboBox()
        for label, _w, _h in self.RESOLUTIONS:
            self._resolution_combo.addItem(label)
        acq_layout.addWidget(self._resolution_combo, 0, 1)

        acq_layout.addWidget(QLabel("Camera Device ID:"), 1, 0)
        self._camera_id_spin = QSpinBox()
        self._camera_id_spin.setRange(0, 10)
        acq_layout.addWidget(self._camera_id_spin, 1, 1)

        root.addWidget(acq_group)

        # ── Focus ─────────────────────────────────────────────────────
        focus_group = QGroupBox("Focus")
        focus_layout = QVBoxLayout(focus_group)

        self._autofocus_cb = QCheckBox("Hardware AutoFocus")
        self._autofocus_cb.toggled.connect(self._on_autofocus_toggled)
        focus_layout.addWidget(self._autofocus_cb)

        slider_row = QHBoxLayout()
        slider_row.addWidget(QLabel("Manual Focus:"))
        self._focus_slider = QSlider(Qt.Orientation.Horizontal)
        self._focus_slider.setRange(0, 750)
        self._focus_slider.valueChanged.connect(self._on_focus_changed)
        slider_row.addWidget(self._focus_slider, 1)
        self._focus_value_label = QLabel("0")
        self._focus_value_label.setMinimumWidth(36)
        slider_row.addWidget(self._focus_value_label)
        focus_layout.addLayout(slider_row)

        self._software_af_btn = QPushButton("Software AutoFocus")
        self._software_af_btn.setObjectName("primary")
        self._software_af_btn.setStyleSheet(
            "QPushButton { background-color: #027A48; color: white; }"
        )
        focus_layout.addWidget(self._software_af_btn)

        root.addWidget(focus_group)

        # ── Picture ───────────────────────────────────────────────────
        pic_group = QGroupBox("Picture")
        pic_grid = QGridLayout(pic_group)

        self._picture_sliders: dict[str, tuple[QSlider, QLabel]] = {}
        slider_defs: list[tuple[str, int, int]] = [
            ("Brightness", -255, 255),
            ("Contrast", 0, 255),
            ("Saturation", 0, 255),
            ("Exposure", -13, 0),
        ]
        for row, (name, lo, hi) in enumerate(slider_defs):
            pic_grid.addWidget(QLabel(f"{name}:"), row, 0)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            value_label = QLabel("0")
            value_label.setMinimumWidth(36)
            slider.valueChanged.connect(
                lambda v, lbl=value_label: lbl.setText(str(v))
            )
            pic_grid.addWidget(slider, row, 1)
            pic_grid.addWidget(value_label, row, 2)
            self._picture_sliders[name.lower()] = (slider, value_label)

        root.addWidget(pic_group)

        # ── Bottom buttons ────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("secondary")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Save Configuration")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(save_btn)

        root.addLayout(btn_row)

        # ── Load current values ───────────────────────────────────────
        self._load_config(current_config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_config(self) -> dict:
        """Return current widget state as a configuration dict."""
        res_idx = self._resolution_combo.currentIndex()
        _, res_w, res_h = self.RESOLUTIONS[res_idx]
        brightness_slider, _ = self._picture_sliders["brightness"]
        contrast_slider, _ = self._picture_sliders["contrast"]
        saturation_slider, _ = self._picture_sliders["saturation"]
        exposure_slider, _ = self._picture_sliders["exposure"]
        return {
            "camera_id": self._camera_id_spin.value(),
            "resolution_w": res_w,
            "resolution_h": res_h,
            "autofocus": self._autofocus_cb.isChecked(),
            "focus": self._focus_slider.value(),
            "brightness": brightness_slider.value(),
            "contrast": contrast_slider.value(),
            "saturation": saturation_slider.value(),
            "exposure": exposure_slider.value(),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_config(self, cfg: dict) -> None:
        """Populate widgets from a configuration dict."""
        self._camera_id_spin.setValue(int(cfg.get("camera_id", 0)))

        # Resolution
        target_w = int(cfg.get("resolution_w", 3840))
        target_h = int(cfg.get("resolution_h", 2160))
        for idx, (_, w, h) in enumerate(self.RESOLUTIONS):
            if w == target_w and h == target_h:
                self._resolution_combo.setCurrentIndex(idx)
                break

        # Focus
        self._autofocus_cb.setChecked(bool(cfg.get("autofocus", False)))
        self._focus_slider.setValue(int(cfg.get("focus", 0)))

        # Picture
        for key in ("brightness", "contrast", "saturation", "exposure"):
            slider, label = self._picture_sliders[key]
            val = int(cfg.get(key, 0))
            slider.setValue(val)
            label.setText(str(val))

    def _on_save(self) -> None:
        """Emit the current configuration and close the dialog."""
        self.config_changed.emit(self.get_config())
        self.accept()

    def _on_focus_changed(self, value: int) -> None:
        """Update the focus value label."""
        self._focus_value_label.setText(str(value))

    def _on_autofocus_toggled(self, checked: bool) -> None:
        """Disable manual focus slider when hardware autofocus is on."""
        self._focus_slider.setEnabled(not checked)

