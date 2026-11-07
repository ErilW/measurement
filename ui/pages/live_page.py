import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QFrame,
    QTableWidget, QTableWidgetItem, QHeaderView, QComboBox, QDoubleSpinBox,
    QMessageBox, QFileDialog, QTabWidget, QCheckBox, QProgressBar, QGroupBox,
    QScrollArea
)

from ui.widgets.camera_view import CameraView
from ui.widgets.model_upload_dialog import ModelUploadDialog
from core.storage import HoleMeasurement, MeasurementRun
from core.metrology_algorithms import (
    BINARIZATION_METHODS,
    SUBPIXEL_METHODS,
    apply_binarization,
    find_best_hole_contour,
    extract_subpixel_points,
    fit_circle_least_squares,
)
from ui.workers.grid_worker import GridSearchWorker


class LivePage(QWidget):
    """Page 1: Live Metrology Inspection & Combinatorial Grid Search Experiment."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller

        self.current_registration = None
        self.latest_frame = None
        self.last_annotated_frame = None
        # This is only an operator attestation for an unchanged plate pose.
        # It is not automatic visual localization.
        self.plate_pose_confirmed = False
        self.grid_worker = None
        self.grid_runs_history: List[MeasurementRun] = []
        self.last_grid_csv_path: Optional[str] = None

        self.chk_bins: Dict[str, QCheckBox] = {}
        self.chk_subpixs: Dict[str, QCheckBox] = {}
        self.chk_models: Dict[str, QCheckBox] = {}

        self._init_ui()

    def _init_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # ── Left: Camera Viewport & Inspection Control Bar ───────
        left = QVBoxLayout()
        left.setSpacing(10)

        self.camera = CameraView("LIVE CAMERA INSPECTION")
        left.addWidget(self.camera, 1)

        # Inspection Command Bar
        cmd_bar = QHBoxLayout()
        cmd_bar.setSpacing(12)

        self.btn_inspect = QPushButton("⚡ INSPECT CURRENT FRAME")
        self.btn_inspect.setObjectName("primary")
        self.btn_inspect.setStyleSheet(
            "QPushButton#primary { font-size: 11pt; font-weight: 800; padding: 12px 28px; background: #1D4ED8; }"
            "QPushButton#primary:hover { background: #1E40AF; }"
        )
        self.btn_inspect.clicked.connect(self.inspect_current_frame)
        cmd_bar.addWidget(self.btn_inspect)

        cmd_bar.addWidget(QLabel("Tolerance:"))
        self.spin_tolerance = QDoubleSpinBox()
        self.spin_tolerance.setRange(0.001, 5.0)
        self.spin_tolerance.setDecimals(3)
        self.spin_tolerance.setValue(0.050)
        self.spin_tolerance.setSuffix(" mm")
        self.spin_tolerance.valueChanged.connect(self._update_live_telemetry_bar)
        cmd_bar.addWidget(self.spin_tolerance)

        self.lbl_stats_summary = QLabel("Run Stats: No run yet")
        self.lbl_stats_summary.setStyleSheet("font-weight:700;color:#1E293B;background:#F1F5F9;padding:6px 14px;border-radius:6px;")
        cmd_bar.addWidget(self.lbl_stats_summary, 1)

        left.addLayout(cmd_bar)

        # ── Persistent Live Telemetry & System Status Footer Bar ──
        telemetry_frame = QFrame()
        telemetry_frame.setStyleSheet(
            "background: #0F172A; color: #FFFFFF; border-radius: 8px; padding: 8px 12px;"
        )
        tele_layout = QHBoxLayout(telemetry_frame)
        tele_layout.setContentsMargins(10, 6, 10, 6)
        tele_layout.setSpacing(16)

        self.lbl_tele_plate = QLabel("Plate: None")
        self.lbl_tele_plate.setStyleSheet("font-weight:700; color: #38BDF8; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_plate)

        self.lbl_tele_model = QLabel("SR Model: RAW")
        self.lbl_tele_model.setStyleSheet("font-weight:700; color: #4ADE80; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_model)

        self.lbl_tele_calib = QLabel("Calibration: No Profile")
        self.lbl_tele_calib.setStyleSheet("font-weight:700; color: #FBBF24; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_calib)

        self.lbl_tele_tol = QLabel("Tol: ±0.050 mm")
        self.lbl_tele_tol.setStyleSheet("font-weight:700; color: #E2E8F0; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_tol)

        tele_layout.addStretch(1)

        self.lbl_tele_holes = QLabel("Holes: 0 registered")
        self.lbl_tele_holes.setStyleSheet("color: #94A3B8; font-size:9pt;")
        tele_layout.addWidget(self.lbl_tele_holes)

        left.addWidget(telemetry_frame)
        root.addLayout(left, 6)

        # ── Right: Metrology Controls, Model Selector, Results & Grid Search ──
        panel = QFrame()
        panel.setObjectName("panel")
        right = QVBoxLayout(panel)
        right.setContentsMargins(14, 12, 14, 12)
        right.setSpacing(10)

        # 1. Active Profile & Plate Header Box
        top_box = QFrame()
        top_box.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px;")
        tb_layout = QVBoxLayout(top_box)
        tb_layout.setSpacing(6)

        row_meta = QHBoxLayout()
        row_meta.addWidget(QLabel("Height Profile:"))
        self.combo_height = QComboBox()
        self.combo_height.currentIndexChanged.connect(self._on_height_changed)
        row_meta.addWidget(self.combo_height, 1)

        row_meta.addWidget(QLabel("Res:"))
        self.lbl_active_res = QLabel("3840×2160")
        self.lbl_active_res.setStyleSheet("font-weight:700;color:#1D4ED8;")
        row_meta.addWidget(self.lbl_active_res)
        tb_layout.addLayout(row_meta)

        reg_bar = QHBoxLayout()
        self.btn_load_reg = QPushButton("📁 Load Registration JSON")
        self.btn_load_reg.setObjectName("secondary")
        self.btn_load_reg.clicked.connect(self._load_registration)
        reg_bar.addWidget(self.btn_load_reg)

        self.lbl_plate_status = QLabel("No plate loaded")
        self.lbl_plate_status.setStyleSheet("font-weight:700;color:#334155;")
        reg_bar.addWidget(self.lbl_plate_status, 1)
        tb_layout.addLayout(reg_bar)

        right.addWidget(top_box)

        # 2. Main Tabbed Results & Grid Search Container
        self.tab_results = QTabWidget()

        # ─────────────────────────────────────────────────────────────
        # TAB 1: Single Run (Live Results Table)
        # ─────────────────────────────────────────────────────────────
        tab_single = QWidget()
        ts_layout = QVBoxLayout(tab_single)
        ts_layout.setContentsMargins(4, 6, 4, 4)
        ts_layout.setSpacing(8)

        # Quick single inspect selectors
        box_single = QFrame()
        box_single.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:6px;")
        bs_layout = QVBoxLayout(box_single)
        bs_layout.setSpacing(4)

        row_s1 = QHBoxLayout()
        row_s1.addWidget(QLabel("SR Model:"))
        self.combo_model = QComboBox()
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        row_s1.addWidget(self.combo_model, 1)

        self.btn_manage_models = QPushButton("📂 Upload .pt")
        self.btn_manage_models.setObjectName("secondary")
        self.btn_manage_models.clicked.connect(self._open_model_dialog)
        row_s1.addWidget(self.btn_manage_models)
        bs_layout.addLayout(row_s1)

        row_s2 = QHBoxLayout()
        row_s2.addWidget(QLabel("Binarization:"))
        self.combo_single_bin = QComboBox()
        self.combo_single_bin.addItems(BINARIZATION_METHODS)
        row_s2.addWidget(self.combo_single_bin, 1)

        row_s2.addWidget(QLabel("Subpixel:"))
        self.combo_single_subpix = QComboBox()
        self.combo_single_subpix.addItems(SUBPIXEL_METHODS)
        row_s2.addWidget(self.combo_single_subpix, 1)
        bs_layout.addLayout(row_s2)

        ts_layout.addWidget(box_single)

        self.table_live = QTableWidget(0, 8)
        self.table_live.setHorizontalHeaderLabels([
            "Hole ID", "Nominal mm", "Measured mm", "Delta mm", "Model", "Subpixel", "Height", "Status"
        ])
        self.table_live.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_live.horizontalHeader().setStretchLastSection(True)
        ts_layout.addWidget(self.table_live, 1)

        self.tab_results.addTab(tab_single, "Single Run")

        # ─────────────────────────────────────────────────────────────
        # TAB 2: Grid Search Combinations (The 3 Checklists!)
        # ─────────────────────────────────────────────────────────────
        tab_grid = QWidget()
        tg_layout = QVBoxLayout(tab_grid)
        tg_layout.setContentsMargins(4, 6, 4, 4)
        tg_layout.setSpacing(8)

        # Scrollable container for the 3 checklists
        scroll_checklists = QScrollArea()
        scroll_checklists.setWidgetResizable(True)
        scroll_checklists.setFixedHeight(220)
        scroll_checklists.setStyleSheet("background:#FAFAFA;border:1px solid #E2E8F0;border-radius:6px;")

        chk_container = QWidget()
        chk_layout = QVBoxLayout(chk_container)
        chk_layout.setContentsMargins(6, 6, 6, 6)
        chk_layout.setSpacing(8)

        # --- Checklist 1: Binarization Algorithm ---
        grp_bin = QGroupBox("1. Binarization Algorithm (Biner Conversion)")
        grp_bin.setStyleSheet("font-weight:700;color:#0F172A;font-size:8.5pt;")
        l_bin = QVBoxLayout(grp_bin)
        l_bin.setSpacing(2)

        row_b_btns = QHBoxLayout()
        btn_bin_all = QPushButton("Select All")
        btn_bin_all.setFixedHeight(20)
        btn_bin_all.clicked.connect(lambda: self._set_checklist_group(self.chk_bins, True))
        btn_bin_none = QPushButton("Clear")
        btn_bin_none.setFixedHeight(20)
        btn_bin_none.clicked.connect(lambda: self._set_checklist_group(self.chk_bins, False))
        row_b_btns.addWidget(btn_bin_all)
        row_b_btns.addWidget(btn_bin_none)
        row_b_btns.addStretch(1)
        l_bin.addLayout(row_b_btns)

        row_b_items = QHBoxLayout()
        for b_name in BINARIZATION_METHODS:
            chk = QCheckBox(b_name)
            chk.setChecked(b_name == "Otsu")  # default Otsu checked
            chk.stateChanged.connect(self._update_grid_combinations_count)
            self.chk_bins[b_name] = chk
            row_b_items.addWidget(chk)
        row_b_items.addStretch(1)
        l_bin.addLayout(row_b_items)
        chk_layout.addWidget(grp_bin)

        # --- Checklist 2: Subpixel Edge & Circle Fitting ---
        grp_sub = QGroupBox("2. Subpixel Edge & Circle Detection Algorithm")
        grp_sub.setStyleSheet("font-weight:700;color:#0F172A;font-size:8.5pt;")
        l_sub = QVBoxLayout(grp_sub)
        l_sub.setSpacing(2)

        row_s_btns = QHBoxLayout()
        btn_sub_all = QPushButton("Select All")
        btn_sub_all.setFixedHeight(20)
        btn_sub_all.clicked.connect(lambda: self._set_checklist_group(self.chk_subpixs, True))
        btn_sub_none = QPushButton("Clear")
        btn_sub_none.setFixedHeight(20)
        btn_sub_none.clicked.connect(lambda: self._set_checklist_group(self.chk_subpixs, False))
        row_s_btns.addWidget(btn_sub_all)
        row_s_btns.addWidget(btn_sub_none)
        row_s_btns.addStretch(1)
        l_sub.addLayout(row_s_btns)

        # 2-column checklist for subpixels
        sub_grid_lay = QHBoxLayout()
        sub_col1 = QVBoxLayout()
        sub_col2 = QVBoxLayout()
        for idx, s_name in enumerate(SUBPIXEL_METHODS):
            chk = QCheckBox(s_name.replace("_", " "))
            chk.setChecked(s_name == "Sobel_Parabola")  # Sobel + Parabola default
            chk.stateChanged.connect(self._update_grid_combinations_count)
            self.chk_subpixs[s_name] = chk
            if idx < 4:
                sub_col1.addWidget(chk)
            else:
                sub_col2.addWidget(chk)
        sub_grid_lay.addLayout(sub_col1)
        sub_grid_lay.addLayout(sub_col2)
        l_sub.addLayout(sub_grid_lay)
        chk_layout.addWidget(grp_sub)

        # --- Checklist 3: Super-Resolution Models ---
        self.grp_model = QGroupBox("3. Super-Resolution Models")
        self.grp_model.setStyleSheet("font-weight:700;color:#0F172A;font-size:8.5pt;")
        l_mod = QVBoxLayout(self.grp_model)
        l_mod.setSpacing(2)

        row_m_btns = QHBoxLayout()
        btn_mod_all = QPushButton("Select All")
        btn_mod_all.setFixedHeight(20)
        btn_mod_all.clicked.connect(lambda: self._set_checklist_group(self.chk_models, True))
        btn_mod_none = QPushButton("Clear")
        btn_mod_none.setFixedHeight(20)
        btn_mod_none.clicked.connect(lambda: self._set_checklist_group(self.chk_models, False))
        row_m_btns.addWidget(btn_mod_all)
        row_m_btns.addWidget(btn_mod_none)
        row_m_btns.addStretch(1)
        l_mod.addLayout(row_m_btns)

        self.mod_checkbox_layout = QHBoxLayout()
        l_mod.addLayout(self.mod_checkbox_layout)
        chk_layout.addWidget(self.grp_model)

        scroll_checklists.setWidget(chk_container)
        tg_layout.addWidget(scroll_checklists)

        # Grid Action Bar
        action_bar = QHBoxLayout()
        self.lbl_combinations_count = QLabel("Combinations: 1 Binarization × 1 Subpixel × 2 Models = 2 Runs")
        self.lbl_combinations_count.setStyleSheet("font-weight:700;color:#1D4ED8;font-size:8.5pt;")
        action_bar.addWidget(self.lbl_combinations_count, 1)

        self.btn_run_grid = QPushButton("🚀 RUN GRID SEARCH")
        self.btn_run_grid.setObjectName("primary")
        self.btn_run_grid.setStyleSheet(
            "QPushButton#primary { font-weight: 800; padding: 8px 18px; background: #059669; }"
            "QPushButton#primary:hover { background: #047857; }"
        )
        self.btn_run_grid.clicked.connect(self.run_grid_search_experiment)
        action_bar.addWidget(self.btn_run_grid)

        self.btn_cancel_grid = QPushButton("🛑 Stop")
        self.btn_cancel_grid.setEnabled(False)
        self.btn_cancel_grid.clicked.connect(self._cancel_grid_search)
        action_bar.addWidget(self.btn_cancel_grid)

        tg_layout.addLayout(action_bar)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        tg_layout.addWidget(self.progress_bar)

        # Results Ranking Matrix Table
        self.table_grid_matrix = QTableWidget(0, 10)
        self.table_grid_matrix.setHorizontalHeaderLabels([
            "Rank", "Model", "Binarization", "Subpixel Method",
            "Holes", "Bias (mm)", "MAE (mm)", "SD (mm)", "MaxAE (mm)", "Pass Rate"
        ])
        self.table_grid_matrix.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_grid_matrix.horizontalHeader().setStretchLastSection(True)
        self.table_grid_matrix.setSelectionBehavior(QTableWidget.SelectRows)
        tg_layout.addWidget(self.table_grid_matrix, 1)

        # Grid Footer
        grid_bot = QHBoxLayout()
        self.lbl_grid_status = QLabel("Ready for Grid Search experiment.")
        self.lbl_grid_status.setStyleSheet("font-size:8.5pt;font-weight:700;color:#475569;")
        grid_bot.addWidget(self.lbl_grid_status, 1)

        self.btn_export_grid = QPushButton("📥 Export Grid CSV")
        self.btn_export_grid.setObjectName("secondary")
        self.btn_export_grid.clicked.connect(self._export_grid_csv)
        grid_bot.addWidget(self.btn_export_grid)

        tg_layout.addLayout(grid_bot)

        self.tab_results.addTab(tab_grid, "🔬 Grid Search Matrix")

        # ─────────────────────────────────────────────────────────────
        # TAB 3: Comparison History (Filter across runs)
        # ─────────────────────────────────────────────────────────────
        tab_history = QWidget()
        th_layout = QVBoxLayout(tab_history)
        th_layout.setContentsMargins(4, 6, 4, 4)
        th_layout.setSpacing(6)

        # Filter bar
        filter_card = QFrame()
        filter_card.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:6px;")
        fc_layout = QVBoxLayout(filter_card)
        fc_layout.setSpacing(4)

        f_row1 = QHBoxLayout()
        f_row1.addWidget(QLabel("Plate:"))
        self.combo_f_plate = QComboBox()
        self.combo_f_plate.currentIndexChanged.connect(self._apply_history_filters)
        f_row1.addWidget(self.combo_f_plate, 1)

        f_row1.addWidget(QLabel("Model:"))
        self.combo_f_model = QComboBox()
        self.combo_f_model.currentIndexChanged.connect(self._apply_history_filters)
        f_row1.addWidget(self.combo_f_model, 1)
        fc_layout.addLayout(f_row1)

        f_row2 = QHBoxLayout()
        f_row2.addWidget(QLabel("Res:"))
        self.combo_f_res = QComboBox()
        self.combo_f_res.currentIndexChanged.connect(self._apply_history_filters)
        f_row2.addWidget(self.combo_f_res, 1)

        f_row2.addWidget(QLabel("Hole:"))
        self.combo_f_hole = QComboBox()
        self.combo_f_hole.currentIndexChanged.connect(self._apply_history_filters)
        f_row2.addWidget(self.combo_f_hole, 1)
        fc_layout.addLayout(f_row2)

        th_layout.addWidget(filter_card)

        self.table_history = QTableWidget(0, 9)
        self.table_history.setHorizontalHeaderLabels([
            "Timestamp", "Plate", "Hole ID", "Nominal mm", "Measured mm", "Delta mm", "Model", "Subpixel", "Status"
        ])
        self.table_history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table_history.horizontalHeader().setStretchLastSection(True)
        th_layout.addWidget(self.table_history, 1)

        hist_bot = QHBoxLayout()
        self.lbl_hist_stats = QLabel("Filtered: 0 records")
        self.lbl_hist_stats.setStyleSheet("font-size:8.5pt;font-weight:700;color:#475569;")
        hist_bot.addWidget(self.lbl_hist_stats, 1)

        self.btn_export_csv = QPushButton("📥 Export Filtered CSV")
        self.btn_export_csv.setObjectName("primary")
        self.btn_export_csv.clicked.connect(self._export_filtered_csv)
        hist_bot.addWidget(self.btn_export_csv)
        th_layout.addLayout(hist_bot)

        self.tab_results.addTab(tab_history, "Comparison History")
        right.addWidget(self.tab_results, 1)

        root.addWidget(panel, 5)

        # Frame listener
        self.controller.frame_ready.connect(self._on_frame)

        # Initial populate
        self._refresh_models_list()
        self._refresh_height_profiles()

    def _set_checklist_group(self, chk_dict: Dict[str, QCheckBox], state: bool):
        for chk in chk_dict.values():
            chk.blockSignals(True)
            chk.setChecked(state)
            chk.blockSignals(False)
        self._update_grid_combinations_count()

    def _update_grid_combinations_count(self):
        n_bin = sum(1 for c in self.chk_bins.values() if c.isChecked())
        n_sub = sum(1 for c in self.chk_subpixs.values() if c.isChecked())
        n_mod = sum(1 for c in self.chk_models.values() if c.isChecked())
        total = n_bin * n_sub * n_mod
        holes_n = len(self.current_registration.get("holes", [])) if self.current_registration else 0
        tot_meas = total * holes_n
        self.lbl_combinations_count.setText(
            f"Combinations: {n_bin} Bin × {n_sub} Subpixel × {n_mod} Models = {total} Runs ({tot_meas} measurements)"
        )

    def _on_frame(self, frame: np.ndarray, timestamp: float):
        self.latest_frame = frame
        if self.last_annotated_frame is None:
            self.camera.set_frame(frame)

    def _open_model_dialog(self):
        dlg = ModelUploadDialog(self.controller.sr, self)
        dlg.exec()
        self._refresh_models_list()

    def _load_registration(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Plate Registration JSON",
            str(self.controller.data_dir / "registrations"),
            "Registration JSON (*.json)"
        )
        if not path:
            return

        import json
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            holes = data.get("holes")
            ref_res = data.get("reference_resolution")
            if not isinstance(holes, list) or not holes:
                raise ValueError("Registration contains no registered holes.")
            if not (
                isinstance(ref_res, (list, tuple))
                and len(ref_res) == 2
                and int(ref_res[0]) > 0
                and int(ref_res[1]) > 0
            ):
                raise ValueError("Registration is missing a valid reference_resolution.")
            for index, hole in enumerate(holes, start=1):
                center = hole.get("center")
                size = float(hole.get("size", 0.0))
                if (
                    not isinstance(center, (list, tuple))
                    or len(center) != 2
                    or not all(np.isfinite(float(v)) for v in center)
                    or not np.isfinite(size)
                    or size <= 0
                ):
                    raise ValueError(f"Registration hole #{index} has invalid center/size.")

            self.current_registration = data
            self.plate_pose_confirmed = False
            pname = data.get("plate_name", Path(path).stem)
            holes_count = len(holes)
            self.lbl_plate_status.setText(f"✓ {pname} ({holes_count} holes)")
            self._update_live_telemetry_bar()
            self._update_grid_combinations_count()
            QMessageBox.information(
                self, "Plate Loaded",
                f"Loaded registration '{pname}' with {holes_count} registered holes."
            )
        except Exception as exc:
            self.current_registration = None
            self.plate_pose_confirmed = False
            self.lbl_plate_status.setText("No valid plate loaded")
            self._update_live_telemetry_bar()
            self._update_grid_combinations_count()
            QMessageBox.critical(self, "Load Error", f"Failed to load registration:\n{exc}")

    def _refresh_models_list(self):
        curr = self.combo_model.currentText()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        models = self.controller.sr.get_all_model_names()
        self.combo_model.addItems(models)
        idx = self.combo_model.findText(curr)
        self.combo_model.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_model.blockSignals(False)

        # Update checklist 3
        for chk in self.chk_models.values():
            chk.setParent(None)
        self.chk_models.clear()

        for m_name in models:
            chk = QCheckBox(m_name)
            chk.setChecked(m_name in ["RAW", "Bicubic"])
            chk.stateChanged.connect(self._update_grid_combinations_count)
            self.chk_models[m_name] = chk
            self.mod_checkbox_layout.addWidget(chk)
        self.mod_checkbox_layout.addStretch(1)

        self._update_grid_combinations_count()

    def _refresh_height_profiles(self):
        self.combo_height.blockSignals(True)
        self.combo_height.clear()
        profiles = self.controller.calibration.list_profiles()
        heights = sorted(list(set(p.height_label for p in profiles)))
        if not heights:
            heights = ["25cm", "30cm", "default"]
        self.combo_height.addItems(heights)
        self.combo_height.blockSignals(False)
        self._update_active_calibration()

    def _update_active_calibration(self):
        w = int(self.controller.camera_config.get("resolution_w", 3840))
        h = int(self.controller.camera_config.get("resolution_h", 2160))
        self.lbl_active_res.setText(f"{w}×{h}")
        ht = self.combo_height.currentText()

        prof = self.controller.calibration.find_profile(ht, w, h)
        self.controller.set_active_profile(prof)
        self._update_live_telemetry_bar()

    def _on_model_changed(self):
        self._update_live_telemetry_bar()

    def _on_height_changed(self):
        self._update_active_calibration()

    def _update_live_telemetry_bar(self):
        if self.current_registration:
            pname = self.current_registration.get("plate_name", "PLATE")
            holes_count = len(self.current_registration.get("holes", []))
            self.lbl_tele_plate.setText(f"Plate: {pname}")
            self.lbl_tele_holes.setText(f"Holes: {holes_count} registered")
        else:
            self.lbl_tele_plate.setText("Plate: None loaded")
            self.lbl_tele_holes.setText("Holes: 0 registered")

        model_name = self.combo_model.currentText() or "RAW"
        self.lbl_tele_model.setText(f"SR Model: {model_name}")

        prof = self.controller.get_active_profile()
        if prof is not None:
            self.lbl_tele_calib.setText(
                f"Calib: {prof.height_label} ({prof.scale_mm_per_px:.4f} mm/px)"
            )
        else:
            self.lbl_tele_calib.setText("Calib: ⚠ No Profile Matched")

        tol = self.spin_tolerance.value()
        self.lbl_tele_tol.setText(f"Tol: ±{tol:.3f} mm")

    # ─────────────────────────────────────────────────────────────────
    # Single Run Inspection
    # ─────────────────────────────────────────────────────────────────
    def _validate_inspection_prerequisites(self):
        """Fail closed unless registration and calibration match the acquired frame."""
        if self.latest_frame is None or getattr(self.latest_frame, "ndim", 0) < 2:
            return False, "Camera feed is not running."
        if not isinstance(self.current_registration, dict):
            return False, "Load a valid plate registration JSON first."
        holes = self.current_registration.get("holes")
        if not isinstance(holes, list) or not holes:
            return False, "The loaded registration contains no registered holes."

        resolution = self.current_registration.get("reference_resolution")
        try:
            ref_w, ref_h = int(resolution[0]), int(resolution[1])
        except (TypeError, ValueError, IndexError):
            return False, "Registration is missing a valid reference_resolution."

        live_h, live_w = self.latest_frame.shape[:2]
        configured_w = int(self.controller.camera_config.get("resolution_w", 0))
        configured_h = int(self.controller.camera_config.get("resolution_h", 0))
        if (ref_w, ref_h) != (live_w, live_h):
            return False, (
                f"Registration reference is {ref_w}x{ref_h}, but live frame is "
                f"{live_w}x{live_h}. Re-register at this resolution. "
                "Scaling saved coordinates is not a substitute for live plate localization."
            )
        if (configured_w, configured_h) != (live_w, live_h):
            return False, (
                f"Configured resolution is {configured_w}x{configured_h}, "
                f"but acquired frame is {live_w}x{live_h}."
            )

        profile = self.controller.calibration.find_profile(
            self.combo_height.currentText(), configured_w, configured_h
        )
        if profile is None:
            return False, (
                f"No calibration profile for {self.combo_height.currentText()} "
                f"at {configured_w}x{configured_h}."
            )
        if (
            self.controller.calibration.get_K(profile) is None
            or self.controller.calibration.get_D(profile) is None
            or self.controller.calibration.get_H(profile) is None
        ):
            return False, "Calibration profile is incomplete: K, D, and H are required."
        if not self.plate_pose_confirmed:
            return False, (
                "The current build has no automatic reference-to-live plate matcher. "
                "Confirm that the physical plate is present in exactly the same position "
                "and orientation as the saved registration before inspection."
            )
        return True, ""

    def inspect_current_frame(self):
        """Execute single metrology inspection run on the latest frame."""
        ready, reason = self._validate_inspection_prerequisites()
        if not ready:
            QMessageBox.warning(
                self, "Inspection Blocked",
                reason + "\n\nNo measurements were generated or saved."
            )
            return

        confirm = QMessageBox.question(
            self,
            "Confirm Registered Plate Pose",
            "Is the same physical plate present, flat, and aligned in exactly the same "
            "position and orientation as its saved registration image?\\n\\n"
            "This is an operator confirmation, not automatic plate detection.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        self.plate_pose_confirmed = True

        model_name = self.combo_model.currentText()
        bin_method = self.combo_single_bin.currentText()
        sub_method = self.combo_single_subpix.currentText()
        ht = self.combo_height.currentText()
        tolerance = self.spin_tolerance.value()

        w = int(self.controller.camera_config.get("resolution_w", 3840))
        h = int(self.controller.camera_config.get("resolution_h", 2160))

        prof = self.controller.calibration.find_profile(ht, w, h)
        if prof is None:
            msg = (
                f"❌ No valid calibration profile found for height '{ht}' and resolution {w}×{h}!\n\n"
                "Please open the 'Calibration' page and perform calibration for this profile."
            )
            QMessageBox.critical(self, "Calibration Missing", msg)
            return

        self.controller.set_active_profile(prof)
        K = self.controller.calibration.get_K(prof)
        D = self.controller.calibration.get_D(prof)
        H = self.controller.calibration.get_H(prof)

        frame = self.latest_frame.copy()

        # Undistort frame
        try:
            undistorted = cv2.undistort(frame, K, D)
        except Exception:
            undistorted = frame.copy()

        holes = self.current_registration.get("holes", [])
        annotated = undistorted.copy()
        meas_list = []
        deltas = []

        img_h, img_w = undistorted.shape[:2]

        for r, hole_data in enumerate(holes):
            hid = hole_data.get("hole_id", f"H{r+1:02d}")
            hname = hole_data.get("name", hid)
            nom = float(hole_data.get("nominal_mm", 10.0))
            center = hole_data.get("center", [img_w / 2.0, img_h / 2.0])
            size_px = float(hole_data.get("size", 100.0))

            cx, cy = float(center[0]), float(center[1])
            radius_px = max(20.0, size_px / 2.0)
            margin = int(radius_px * 1.5)

            x1 = max(0, int(cx - margin))
            y1 = max(0, int(cy - margin))
            x2 = min(img_w, int(cx + margin))
            y2 = min(img_h, int(cy + margin))

            crop = undistorted[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                continue

            sr_scale = 1 if model_name == "RAW" else 4
            sr_crop = self.controller.sr.apply_sr(crop, model_name)

            if len(sr_crop.shape) == 3:
                gray_crop = cv2.cvtColor(sr_crop, cv2.COLOR_BGR2GRAY)
            else:
                gray_crop = sr_crop

            binary_crop = apply_binarization(gray_crop, method=bin_method)
            best_cnt = find_best_hole_contour(
                binary_crop,
                min_area=30.0,
                expected_center=(gray_crop.shape[1] / 2.0, gray_crop.shape[0] / 2.0),
            )

            measured_d_mm = 0.0
            if best_cnt is not None:
                sub_pts = extract_subpixel_points(gray_crop, best_cnt, method=sub_method)
                if len(sub_pts) >= 5:
                    u_full = x1 + sub_pts[:, 0] / float(sr_scale)
                    v_full = y1 + sub_pts[:, 1] / float(sr_scale)
                    pts_full = np.column_stack([u_full, v_full]).astype(np.float32).reshape(-1, 1, 2)

                    pts_mm = cv2.perspectiveTransform(pts_full, H).reshape(-1, 2)
                    fit_res = fit_circle_least_squares(pts_mm)
                    if fit_res is not None:
                        measured_d_mm = float(fit_res["diameter"])

            if not np.isfinite(measured_d_mm) or measured_d_mm <= 0.0:
                QMessageBox.warning(
                    self, "Measurement Failed",
                    f"Could not extract a valid contour/circle measurement for {hid}. "
                    "The inspection was aborted and no run was saved."
                )
                return

            delta_d = measured_d_mm - nom
            deltas.append(delta_d)
            status = "PASS" if abs(delta_d) <= tolerance else "FAIL"
            status_color = (0, 220, 90) if status == "PASS" else (0, 0, 255)

            cv2.circle(annotated, (int(cx), int(cy)), int(radius_px), status_color, 2)
            cv2.circle(annotated, (int(cx), int(cy)), 3, status_color, -1)
            label = f"{hname}: {measured_d_mm:.3f} mm (Δ{delta_d:+.3f})"
            cv2.putText(annotated, label, (int(cx - radius_px), int(cy + radius_px + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

            hm = HoleMeasurement(
                hole_id=hid,
                hole_name=hname,
                nominal_mm=nom,
                measured_mm=measured_d_mm,
                delta_mm=delta_d,
                center_x_px=cx,
                center_y_px=cy,
                diameter_px=size_px,
                status=status,
                binarization_method=bin_method,
                subpixel_method=sub_method,
            )
            meas_list.append(hm)

        # Update table
        self.table_live.setRowCount(len(meas_list))
        for r, hm in enumerate(meas_list):
            self.table_live.setItem(r, 0, QTableWidgetItem(hm.hole_id))
            self.table_live.setItem(r, 1, QTableWidgetItem(f"{hm.nominal_mm:.3f}"))
            self.table_live.setItem(r, 2, QTableWidgetItem(f"{hm.measured_mm:.3f}"))
            self.table_live.setItem(r, 3, QTableWidgetItem(f"{hm.delta_mm:+.3f}"))
            self.table_live.setItem(r, 4, QTableWidgetItem(model_name))
            self.table_live.setItem(r, 5, QTableWidgetItem(sub_method))
            self.table_live.setItem(r, 6, QTableWidgetItem(ht))

            st_item = QTableWidgetItem(hm.status)
            st_item.setForeground(Qt.darkGreen if hm.status == "PASS" else Qt.red)
            self.table_live.setItem(r, 7, st_item)

        self.last_annotated_frame = annotated
        self.camera.set_frame(annotated)

        # Calculate stats
        if deltas:
            bias = float(np.mean(deltas))
            mae = float(np.mean(np.abs(deltas)))
            sd = float(np.std(deltas))
            max_ae = float(np.max(np.abs(deltas)))
            self.lbl_stats_summary.setText(
                f"Bias: {bias:+.4f} mm | MAE: {mae:.4f} mm | SD: {sd:.4f} mm | MaxAE: {max_ae:.4f} mm"
            )
        else:
            bias = mae = sd = max_ae = 0.0

        # Save run
        run_id = f"RUN_{uuid.uuid4().hex[:8].upper()}"
        plate_id = self.current_registration.get("registration_id", "PLATE_01")
        plate_name = self.current_registration.get("plate_name", plate_id)

        run = MeasurementRun(
            run_id=run_id,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            plate_id=plate_id,
            plate_name=plate_name,
            model=model_name,
            binarization_method=bin_method,
            subpixel_method=sub_method,
            resolution=f"{w}x{h}",
            height_profile=ht,
            calibration_profile_id=prof.profile_id,
            tolerance_mm=tolerance,
            holes=meas_list,
            camera_settings=dict(self.controller.camera_config),
            bias_mm=bias,
            mae_mm=mae,
            sd_mm=sd,
            max_ae_mm=max_ae,
        )

        self.controller.storage.save_run(run)
        self._refresh_history_filters()
        self.tab_results.setCurrentIndex(0)  # Switch to Single Run tab

    # ─────────────────────────────────────────────────────────────────
    # Combinatorial Grid Search Experiment Runner
    # ─────────────────────────────────────────────────────────────────
    def run_grid_search_experiment(self):
        """Start the background grid search worker across all checked algorithms."""
        ready, reason = self._validate_inspection_prerequisites()
        if not ready:
            QMessageBox.warning(
                self, "Grid Search Blocked",
                reason + "\\n\\nNo grid runs were started."
            )
            return

        confirm = QMessageBox.question(
            self,
            "Confirm Registered Plate Pose",
            "Is the same physical plate present, flat, and aligned in exactly the same "
            "position and orientation as its saved registration image?\\n\\n"
            "This is an operator confirmation, not automatic plate detection.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        self.plate_pose_confirmed = True

        sel_bins = [name for name, chk in self.chk_bins.items() if chk.isChecked()]
        sel_subs = [name for name, chk in self.chk_subpixs.items() if chk.isChecked()]
        sel_mods = [name for name, chk in self.chk_models.items() if chk.isChecked()]

        confirm = QMessageBox.question(
            self,
            "Confirm Registered Plate Pose",
            "Is the same physical plate present, flat, and aligned in exactly the same "
            "position and orientation as its saved registration image?\\n\\n"
            "This is an operator confirmation, not automatic plate detection.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        self.plate_pose_confirmed = True

        if not sel_bins:
            QMessageBox.warning(self, "Checklist Incomplete", "Please select at least 1 Binarization method.")
            return
        if not sel_subs:
            QMessageBox.warning(self, "Checklist Incomplete", "Please select at least 1 Subpixel method.")
            return
        if not sel_mods:
            QMessageBox.warning(self, "Checklist Incomplete", "Please select at least 1 Super-Resolution model.")
            return

        ready, reason = self._validate_inspection_prerequisites()
        if not ready:
            QMessageBox.warning(
                self, "Grid Search Blocked",
                reason + "\n\nNo grid runs were started."
            )
            return

        ht = self.combo_height.currentText()
        w = int(self.controller.camera_config.get("resolution_w", 3840))
        h = int(self.controller.camera_config.get("resolution_h", 2160))
        prof = self.controller.calibration.find_profile(ht, w, h)
        self.btn_run_grid.setEnabled(False)
        self.btn_cancel_grid.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.table_grid_matrix.setRowCount(0)
        self.grid_runs_history.clear()

        # Undistort current frame for the experiment
        K = self.controller.calibration.get_K(prof)
        D = self.controller.calibration.get_D(prof)
        try:
            undistorted = cv2.undistort(self.latest_frame, K, D)
        except Exception:
            undistorted = self.latest_frame.copy()

        self.grid_worker = GridSearchWorker(
            frame=undistorted,
            registration=self.current_registration,
            calib_profile=prof,
            selected_binarizations=sel_bins,
            selected_subpixels=sel_subs,
            selected_models=sel_mods,
            tolerance=self.spin_tolerance.value(),
            sr_controller=self.controller.sr,
            storage=self.controller.storage,
            camera_config=self.controller.camera_config,
            parent=self,
        )
        self.grid_worker.progress.connect(self._on_grid_progress)
        self.grid_worker.run_finished.connect(self._on_grid_run_finished)
        self.grid_worker.finished_all.connect(self._on_grid_finished_all)
        self.grid_worker.error_occurred.connect(self._on_grid_error)
        self.grid_worker.start()

    def _cancel_grid_search(self):
        if self.grid_worker and self.grid_worker.isRunning():
            self.lbl_grid_status.setText("Stopping grid search...")
            self.grid_worker.cancel()
            self.grid_worker.wait(3000)
            self._on_grid_cleanup()

    def _on_grid_progress(self, current: int, total: int, msg: str):
        pct = int(current / total * 100.0) if total > 0 else 0
        self.progress_bar.setValue(pct)
        self.lbl_grid_status.setText(msg)

    def _on_grid_run_finished(self, run: MeasurementRun):
        self.grid_runs_history.append(run)
        self._refresh_grid_matrix_table()

    def _refresh_grid_matrix_table(self):
        sorted_runs = sorted(self.grid_runs_history, key=lambda r: r.mae_mm)
        self.table_grid_matrix.setRowCount(len(sorted_runs))

        for rank, r in enumerate(sorted_runs, start=1):
            pass_count = sum(1 for h in r.holes if h.status == "PASS")
            tot_count = len(r.holes)
            pass_rate = (pass_count / tot_count * 100.0) if tot_count > 0 else 0.0

            self.table_grid_matrix.setItem(rank - 1, 0, QTableWidgetItem(f"#{rank}"))
            self.table_grid_matrix.setItem(rank - 1, 1, QTableWidgetItem(r.model))
            self.table_grid_matrix.setItem(rank - 1, 2, QTableWidgetItem(r.binarization_method))
            self.table_grid_matrix.setItem(rank - 1, 3, QTableWidgetItem(r.subpixel_method))
            self.table_grid_matrix.setItem(rank - 1, 4, QTableWidgetItem(str(tot_count)))
            self.table_grid_matrix.setItem(rank - 1, 5, QTableWidgetItem(f"{r.bias_mm:+.4f}"))

            item_mae = QTableWidgetItem(f"{r.mae_mm:.4f}")
            if r.mae_mm <= 0.05:
                item_mae.setForeground(Qt.darkGreen)
            self.table_grid_matrix.setItem(rank - 1, 6, item_mae)

            self.table_grid_matrix.setItem(rank - 1, 7, QTableWidgetItem(f"{r.sd_mm:.4f}"))
            self.table_grid_matrix.setItem(rank - 1, 8, QTableWidgetItem(f"{r.max_ae_mm:.4f}"))

            item_pass = QTableWidgetItem(f"{pass_rate:.1f}% ({pass_count}/{tot_count})")
            item_pass.setForeground(Qt.darkGreen if pass_rate >= 80.0 else (Qt.red if pass_rate < 50.0 else Qt.darkYellow))
            self.table_grid_matrix.setItem(rank - 1, 9, item_pass)

    def _on_grid_finished_all(self, all_runs: List[MeasurementRun], csv_path: str):
        self.last_grid_csv_path = csv_path
        self._on_grid_cleanup()
        self.lbl_grid_status.setText(f"✓ Completed {len(all_runs)} combinations. Saved to: {Path(csv_path).name}")
        self._refresh_history_filters()
        QMessageBox.information(
            self, "Grid Search Finished",
            f"✓ Successfully completed {len(all_runs)} algorithm combinations!\n\n"
            f"Results exported to:\n{csv_path}"
        )

    def _on_grid_error(self, err_msg: str):
        self._on_grid_cleanup()
        self.lbl_grid_status.setText(f"❌ Error: {err_msg}")
        QMessageBox.critical(self, "Grid Search Error", err_msg)

    def _on_grid_cleanup(self):
        self.btn_run_grid.setEnabled(True)
        self.btn_cancel_grid.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.grid_worker = None

    def _export_grid_csv(self):
        if not self.last_grid_csv_path or not Path(self.last_grid_csv_path).exists():
            QMessageBox.information(self, "No Grid Run", "Run a grid search experiment first.")
            return

        dest_path, _ = QFileDialog.getSaveFileName(
            self, "Save Grid Search CSV", "grid_search_experiment.csv", "CSV Files (*.csv)"
        )
        if not dest_path:
            return

        import shutil
        shutil.copy2(self.last_grid_csv_path, dest_path)
        QMessageBox.information(self, "Exported", f"✓ Grid Search CSV exported to:\n{dest_path}")

    # ─────────────────────────────────────────────────────────────────
    # History Filtering
    # ─────────────────────────────────────────────────────────────────
    def _refresh_history_filters(self):
        all_runs = self.controller.storage.load_all_runs()
        plates = sorted(list(set(r.plate_name for r in all_runs)))
        models = sorted(list(set(r.model for r in all_runs)))
        resolutions = sorted(list(set(r.resolution for r in all_runs)))
        holes = set()
        for r in all_runs:
            for h in r.holes:
                holes.add(h.hole_name)
        holes = sorted(list(holes))

        for combo, items in (
            (self.combo_f_plate, ["All Plates"] + plates),
            (self.combo_f_model, ["All Models"] + models),
            (self.combo_f_res, ["All Resolutions"] + resolutions),
            (self.combo_f_hole, ["All Holes"] + holes),
        ):
            curr = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(items)
            idx = combo.findText(curr)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)

        self._apply_history_filters()

    def _apply_history_filters(self):
        f_plate = self.combo_f_plate.currentText()
        f_model = self.combo_f_model.currentText()
        f_res = self.combo_f_res.currentText()
        f_hole = self.combo_f_hole.currentText()

        all_runs = self.controller.storage.load_all_runs()
        filtered_rows = []
        all_deltas = []

        for r in all_runs:
            if f_plate != "All Plates" and r.plate_name != f_plate:
                continue
            if f_model != "All Models" and r.model != f_model:
                continue
            if f_res != "All Resolutions" and r.resolution != f_res:
                continue

            for h in r.holes:
                if f_hole != "All Holes" and h.hole_name != f_hole:
                    continue
                filtered_rows.append((r, h))
                all_deltas.append(h.delta_mm)

        self.table_history.setRowCount(len(filtered_rows))
        for idx, (r, h) in enumerate(filtered_rows):
            self.table_history.setItem(idx, 0, QTableWidgetItem(r.timestamp))
            self.table_history.setItem(idx, 1, QTableWidgetItem(r.plate_name))
            self.table_history.setItem(idx, 2, QTableWidgetItem(h.hole_name))
            self.table_history.setItem(idx, 3, QTableWidgetItem(f"{h.nominal_mm:.3f}"))
            self.table_history.setItem(idx, 4, QTableWidgetItem(f"{h.measured_mm:.3f}"))
            self.table_history.setItem(idx, 5, QTableWidgetItem(f"{h.delta_mm:+.3f}"))
            self.table_history.setItem(idx, 6, QTableWidgetItem(r.model))
            self.table_history.setItem(idx, 7, QTableWidgetItem(r.subpixel_method))

            st_item = QTableWidgetItem(h.status)
            st_item.setForeground(Qt.darkGreen if h.status == "PASS" else Qt.red)
            self.table_history.setItem(idx, 8, st_item)

        if all_deltas:
            b = np.mean(all_deltas)
            m = np.mean(np.abs(all_deltas))
            s = np.std(all_deltas)
            mx = np.max(np.abs(all_deltas))
            self.lbl_hist_stats.setText(
                f"Records: {len(filtered_rows)} | Bias: {b:+.4f} mm | MAE: {m:.4f} mm | SD: {s:.4f} mm | MaxAE: {mx:.4f} mm"
            )
        else:
            self.lbl_hist_stats.setText("Filtered: 0 records")

    def _export_filtered_csv(self):
        f_plate = self.combo_f_plate.currentText()
        f_model = self.combo_f_model.currentText()
        f_res = self.combo_f_res.currentText()

        all_runs = self.controller.storage.load_all_runs()
        runs_to_export = []
        for r in all_runs:
            if f_plate != "All Plates" and r.plate_name != f_plate:
                continue
            if f_model != "All Models" and r.model != f_model:
                continue
            if f_res != "All Resolutions" and r.resolution != f_res:
                continue
            runs_to_export.append(r)

        if not runs_to_export:
            QMessageBox.information(self, "No Records", "No records match the current filter.")
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Filtered CSV", "filtered_measurements.csv", "CSV Files (*.csv)"
        )
        if not out_path:
            return

        self.controller.storage.export_filtered_csv(runs_to_export, Path(out_path))
        QMessageBox.information(self, "Export Complete", f"✓ Exported {len(runs_to_export)} runs to:\n{out_path}")

    def on_activated(self):
        self._refresh_models_list()
        self._refresh_height_profiles()
        self._refresh_history_filters()
        self._update_live_telemetry_bar()
        self.last_annotated_frame = None
