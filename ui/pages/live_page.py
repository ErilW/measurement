import os
import time
import uuid
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QFrame,
    QTableWidget, QTableWidgetItem, QHeaderView, QComboBox, QDoubleSpinBox,
    QMessageBox, QFileDialog, QTabWidget, QCheckBox, QProgressBar, QGroupBox,
    QScrollArea, QTreeWidget, QTreeWidgetItem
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
from core.plate_detection import (
    detect_plate_and_holes, map_reference_holes_to_live,
    assign_registered_ids, assign_ids_canonical, transfer_ids_to_live,
    rectify_plate, detect_holes_rectified,
)
from core.mic import measure_hole_mic

MEASURE_METHODS = ["MIC (ukuran fungsional)", "Fit LS (kontur)"]


class _PrepareModelThread(QThread):
    """Background download/prepare of one official SR model."""

    done = Signal(str)
    failed = Signal(str, str)

    def __init__(self, sr_manager, model_name, parent=None):
        super().__init__(parent)
        self._sr = sr_manager
        self._name = model_name

    def run(self):
        try:
            self._sr.prepare_model(self._name)
            self.done.emit(self._name)
        except Exception as exc:  # surfaced verbatim to the user
            import traceback
            print(f"[prepare] model {self._name} GAGAL disiapkan, "
                  f"traceback lengkap:", flush=True)
            traceback.print_exc()
            self.failed.emit(self._name, str(exc))


class LivePage(QWidget):
    """Page 1: Live Metrology Inspection & Combinatorial Grid Search Experiment."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller

        self.current_registration = None
        self.current_registration_path: Optional[Path] = None
        self.latest_frame = None
        self.last_annotated_frame = None
        # Folder image mode: when a file is picked in the tree, it (not
        # the camera) feeds the center view and the inspection.
        self.use_file_image = False
        self.file_image_path: Optional[Path] = None
        self.grid_worker = None
        self.grid_runs_history: List[MeasurementRun] = []
        self.last_grid_csv_path: Optional[str] = None

        self.chk_methods4: Dict[str, QCheckBox] = {}
        self._prepared_models = set()
        self._prepare_thread = None
        self._pending_grid_args = None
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
        last_tol = self.controller.session_state.get("last_tolerance")
        self.spin_tolerance.setValue(float(last_tol) if last_tol is not None else 0.050)
        self.spin_tolerance.setSuffix(" mm")
        self.spin_tolerance.valueChanged.connect(
            lambda v: (
                self.controller.save_session_state(last_tolerance=float(v)),
                self._update_live_telemetry_bar(),
            )
        )
        cmd_bar.addWidget(self.spin_tolerance)

        self.lbl_stats_summary = QLabel("Run Stats: No run yet")
        self.lbl_stats_summary.setStyleSheet("font-weight:700;color:#1E293B;background:#F1F5F9;padding:6px 14px;border-radius:6px;")
        cmd_bar.addWidget(self.lbl_stats_summary, 1)

        left.addLayout(cmd_bar)

        # Progress bar Inspeksi (SR + pengukuran): disembunyikan sampai
        # INSPECT ditekan, supaya pengguna tahu proses sedang jalan dan
        # sampai di tahap mana. (Progress bar grid search terpisah.)
        self.progress_inspect = QProgressBar()
        self.progress_inspect.setVisible(False)
        self.progress_inspect.setTextVisible(True)
        self.progress_inspect.setRange(0, 100)
        self.progress_inspect.setValue(0)
        left.addWidget(self.progress_inspect)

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

        self.lbl_tele_method = QLabel("Metode: LS_KONTUR")
        self.lbl_tele_method.setStyleSheet("font-weight:700; color: #C084FC; font-size:9.5pt;")
        tele_layout.addWidget(self.lbl_tele_method)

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

        self.calib_row_widget = QWidget()
        row_meta = QHBoxLayout(self.calib_row_widget)
        row_meta.setContentsMargins(0, 0, 0, 0)
        row_meta.addWidget(QLabel("Program Calibration:"))
        self.combo_calibration = QComboBox()
        self.combo_calibration.currentIndexChanged.connect(self._on_calibration_selection_changed)
        row_meta.addWidget(self.combo_calibration, 1)
        self.btn_bind_calibration = QPushButton("Bind to Program")
        self.btn_bind_calibration.setObjectName("secondary")
        self.btn_bind_calibration.clicked.connect(self._bind_calibration_to_registration)
        row_meta.addWidget(self.btn_bind_calibration)

        row_meta.addWidget(QLabel("Camera Res:"))
        self.lbl_active_res = QLabel("3840×2160")
        self.lbl_active_res.setStyleSheet("font-weight:700;color:#1D4ED8;")
        row_meta.addWidget(self.lbl_active_res)
        tb_layout.addWidget(self.calib_row_widget)

        reg_bar = QHBoxLayout()
        reg_bar.addWidget(QLabel("Plate:"))
        self.combo_plate = QComboBox()
        self.combo_plate.currentIndexChanged.connect(self._on_plate_selected)
        reg_bar.addWidget(self.combo_plate, 1)

        self.btn_load_reg = QPushButton("📁 Browse…")
        self.btn_load_reg.setObjectName("secondary")
        self.btn_load_reg.setToolTip("Load external Registration JSON file")
        self.btn_load_reg.clicked.connect(self._load_registration)
        reg_bar.addWidget(self.btn_load_reg)
        tb_layout.addLayout(reg_bar)

        self.lbl_plate_status = QLabel("No plate loaded")
        self.lbl_plate_status.setStyleSheet("font-weight:700;color:#334155;font-size:8.5pt;")
        tb_layout.addWidget(self.lbl_plate_status)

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

        # Quick single inspect selectors (Research Mode)
        self.box_single = QFrame()
        self.box_single.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:6px;")
        bs_layout = QVBoxLayout(self.box_single)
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
        row_s2.addWidget(QLabel("Metode Ukur:"))
        self.combo_method = QComboBox()
        from core.stage4_battery import BATTERY_METHODS as _BATT2
        self.combo_method.addItems(_BATT2)
        self.combo_method.addItems(MEASURE_METHODS)
        last_method = self.controller.session_state.get("last_method")
        if last_method:
            idx_m = self.combo_method.findText(last_method)
            if idx_m >= 0:
                self.combo_method.setCurrentIndex(idx_m)
        self.combo_method.currentTextChanged.connect(
            lambda m: self.controller.save_session_state(last_method=m)
        )
        row_s2.addWidget(self.combo_method, 1)
        bs_layout.addLayout(row_s2)

        ts_layout.addWidget(self.box_single)

        self.table_live = QTableWidget(0, 8)
        self.table_live.setHorizontalHeaderLabels([
            "Hole ID", "Nominal mm", "Measured mm", "Delta mm", "Model", "Metode", "Height", "Status"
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

        # --- Checklist 1: Stage-4 battery methods ---
        grp_bin = QGroupBox("1. Metode Tahap 4")
        grp_bin.setStyleSheet("font-weight:700;color:#0F172A;font-size:8.5pt;")
        l_bin = QVBoxLayout(grp_bin)
        l_bin.setSpacing(2)

        row_b_btns = QHBoxLayout()
        btn_bin_all = QPushButton("Select All")
        btn_bin_all.setFixedHeight(20)
        btn_bin_all.clicked.connect(lambda: self._set_checklist_group(self.chk_methods4, True))
        btn_bin_none = QPushButton("Clear")
        btn_bin_none.setFixedHeight(20)
        btn_bin_none.clicked.connect(lambda: self._set_checklist_group(self.chk_methods4, False))
        row_b_btns.addWidget(btn_bin_all)
        row_b_btns.addWidget(btn_bin_none)
        row_b_btns.addStretch(1)
        l_bin.addLayout(row_b_btns)

        from core.stage4_battery import BATTERY_METHODS as _BATT
        met_grid = QHBoxLayout()
        met_col1 = QVBoxLayout()
        met_col2 = QVBoxLayout()
        for idx, m_name in enumerate(_BATT):
            chk = QCheckBox(m_name)
            chk.setChecked(True)
            chk.stateChanged.connect(self._update_grid_combinations_count)
            self.chk_methods4[m_name] = chk
            (met_col1 if idx < 5 else met_col2).addWidget(chk)
        met_grid.addLayout(met_col1)
        met_grid.addLayout(met_col2)
        l_bin.addLayout(met_grid)
        chk_layout.addWidget(grp_bin)

        # --- Checklist 3: Super-Resolution Models ---
        self.grp_model = QGroupBox("2. Super-Resolution Models")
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
        self.lbl_combinations_count = QLabel("Combinations: 9 Metode Tahap 4 × 2 Models = 18 Runs")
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
        self.table_grid_matrix = QTableWidget(0, 9)
        self.table_grid_matrix.setHorizontalHeaderLabels([
            "Rank", "Model", "Metode Tahap 4",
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

        # Frame & controller listeners
        self.controller.frame_ready.connect(self._on_frame)
        self.controller.registration_changed.connect(self._on_controller_registration_changed)
        self.controller.active_profile_changed.connect(self._on_controller_profile_changed)
        self.controller.ui_mode_changed.connect(self._apply_ui_mode)

        # Initial populate + auto-load last session (langsung jalan)
        self._refresh_models_list()
        self._refresh_plates_list()
        self._auto_load_initial_state()
        self._apply_ui_mode(self.controller.ui_mode)

    def apply_inspection_settings(self, model: str, method: str, tolerance: float):
        """Apply SR model, Edge/MIC method, and tolerance from Settings popup."""
        if model:
            idx_m = self.combo_model.findText(model)
            if idx_m >= 0:
                self.combo_model.setCurrentIndex(idx_m)
            self.controller.save_session_state(last_model=model)
        if method:
            idx_met = self.combo_method.findText(method)
            if idx_met >= 0:
                self.combo_method.setCurrentIndex(idx_met)
            self.controller.save_session_state(last_method=method)
        self.spin_tolerance.setValue(float(tolerance))
        self.controller.save_session_state(last_tolerance=float(tolerance))
        self._update_live_telemetry_bar()

    def _apply_ui_mode(self, mode: str):
        is_res = (mode == "research")
        self.calib_row_widget.setVisible(is_res)
        self.lbl_plate_status.setVisible(is_res)
        self.box_single.setVisible(is_res)
        self.tab_results.setTabVisible(1, is_res)
        self.tab_results.setTabVisible(2, is_res)
        self.tab_results.tabBar().setVisible(is_res)
        if not is_res and self.tab_results.currentIndex() != 0:
            self.tab_results.setCurrentIndex(0)
        for col in (4, 5, 6):
            self.table_live.setColumnHidden(col, not is_res)

    def _set_checklist_group(self, chk_dict: Dict[str, QCheckBox], state: bool):
        for chk in chk_dict.values():
            chk.blockSignals(True)
            chk.setChecked(state)
            chk.blockSignals(False)
        self._update_grid_combinations_count()

    def _update_grid_combinations_count(self):
        n_met = sum(1 for c in self.chk_methods4.values() if c.isChecked())
        n_mod = sum(1 for c in self.chk_models.values() if c.isChecked())
        total = n_met * n_mod
        holes_n = len(self.current_registration.get("holes", [])) if self.current_registration else 0
        tot_meas = total * holes_n
        self.lbl_combinations_count.setText(
            f"Combinations: {n_met} Metode Tahap 4 × {n_mod} Models = {total} Runs ({tot_meas} measurements)"
        )

    def _on_frame(self, frame: np.ndarray, timestamp: float):
        if self.use_file_image:
            return  # a picked file, not the camera, owns the view
        self.latest_frame = frame
        if self.last_annotated_frame is None:
            self.camera.set_frame(frame)

    # ─────────────────────────────────────────────────────────────────
    # Folder image tree
    # ─────────────────────────────────────────────────────────────────
    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def _panel_status(self, text: str):
        panel = getattr(self.controller, "image_panel", None)
        if panel is not None:
            panel.set_status(text)

    def accept_tree_image(self, image, path: str):
        self.use_file_image = True
        self.file_image_path = Path(path)
        self.latest_frame = image
        self.last_annotated_frame = None
        self.camera.set_frame(image)
        h, w = image.shape[:2]
        self._panel_status(f"Sumber: file {Path(path).name} ({w}x{h})")
        self._update_active_calibration()

    def accept_camera_mode(self):
        self.use_file_image = False
        self.file_image_path = None
        self.last_annotated_frame = None
        self._panel_status("Sumber: kamera")

    def _open_model_dialog(self):
        dlg = ModelUploadDialog(self.controller.sr, self)
        dlg.exec()
        self._refresh_models_list()

    def _auto_load_initial_state(self):
        """Auto-load last used (or first available) plate and best calibration on startup."""
        last_reg = self.controller.session_state.get("last_registration_path")
        loaded = False
        if last_reg and Path(last_reg).exists():
            try:
                data, p = self.controller.load_registration_file(last_reg)
                if data is not None:
                    loaded = True
            except Exception:
                loaded = False
        if not loaded and self.combo_plate.count() > 0:
            first_path = self.combo_plate.itemData(0)
            if first_path:
                try:
                    self.controller.load_registration_file(first_path)
                    loaded = True
                except Exception:
                    pass
        if not loaded:
            self._refresh_calibration_profiles()

    def _refresh_plates_list(self):
        regs = self.controller.list_registrations()
        curr_path = str(self.current_registration_path) if self.current_registration_path else ""
        self.combo_plate.blockSignals(True)
        self.combo_plate.clear()
        for entry in regs:
            label = f"{entry['plate_name']} ({entry['holes_count']} holes)"
            self.combo_plate.addItem(label, str(entry["path"]))
        if curr_path:
            idx = self.combo_plate.findData(curr_path)
            if idx >= 0:
                self.combo_plate.setCurrentIndex(idx)
        self.combo_plate.blockSignals(False)

    def _on_plate_selected(self, index: int):
        path = self.combo_plate.itemData(index)
        if not path:
            return
        try:
            self.controller.load_registration_file(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load registration:\n{exc}")

    def _on_controller_registration_changed(self, data, path_str: str):
        self._refresh_plates_list()
        if data is None:
            return
        self._apply_registration(data, path_str)

    def _on_controller_profile_changed(self, profile):
        if profile is None:
            return
        idx = self.combo_calibration.findData(profile.profile_id)
        if idx >= 0 and self.combo_calibration.currentIndex() != idx:
            self.combo_calibration.blockSignals(True)
            self.combo_calibration.setCurrentIndex(idx)
            self.combo_calibration.blockSignals(False)
            self._update_live_telemetry_bar()

    def _apply_registration(self, data: dict, path_str: str):
        self.current_registration = data
        self.current_registration_path = Path(path_str) if path_str else None
        # Sync tolerance spinbox: plate override if present, else global preference default
        plate_tol = data.get("tolerance_mm")
        target_tol = float(plate_tol) if (plate_tol is not None and float(plate_tol) > 0) else self.controller.default_tolerance_mm()
        self.spin_tolerance.blockSignals(True)
        self.spin_tolerance.setValue(target_tol)
        self.spin_tolerance.blockSignals(False)
        if path_str:
            idx = self.combo_plate.findData(path_str)
            if idx >= 0:
                self.combo_plate.blockSignals(True)
                self.combo_plate.setCurrentIndex(idx)
                self.combo_plate.blockSignals(False)
        self._refresh_calibration_profiles()
        pname = data.get("plate_name", Path(path_str).stem if path_str else "PLATE")
        holes_count = len(data.get("holes", []))
        binding_id = data.get("calibration_profile_id")
        bound = self.controller.calibration.load_profile(binding_id) if binding_id else None
        if bound:
            binding_text = f"Locked: {bound.height_label} @ {bound.resolution_w}×{bound.resolution_h}"
        else:
            sel = self._selected_calibration_profile()
            if sel and self.controller.is_profile_usable(sel):
                binding_text = f"Auto-calib: {sel.height_label} @ {sel.resolution_w}×{sel.resolution_h}"
            elif binding_id:
                binding_text = "Calibration binding missing (auto-fallback)"
            else:
                binding_text = "Calibration unbound"
        self.lbl_plate_status.setText(f"✓ {pname} ({holes_count} holes) | {binding_text}")
        self._update_live_telemetry_bar()
        self._update_grid_combinations_count()

    def _load_registration(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Plate Registration JSON",
            str(self.controller.data_dir / "registrations"),
            "Registration JSON (*.json)"
        )
        if not path:
            return

        try:
            self.controller.load_registration_file(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", f"Failed to load registration:\n{exc}")

    def _refresh_models_list(self):
        curr = self.combo_model.currentText() or self.controller.session_state.get("last_model", "")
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

    def _refresh_calibration_profiles(self):
        binding_id = self.current_registration.get("calibration_profile_id") if self.current_registration else None
        self.combo_calibration.blockSignals(True)
        self.combo_calibration.clear()
        profiles = self.controller.calibration.list_profiles()
        for profile in profiles:
            scale_txt = f"{profile.scale_mm_per_px:.4f}mm/px" if getattr(profile, "scale_mm_per_px", 0.0) > 0 else "no-scale"
            label = (f"{profile.height_label} @ {profile.resolution_w}×{profile.resolution_h} "
                     f"[{scale_txt}, K:{'✓' if profile.camera_matrix is not None else '✗'}, "
                     f"H:{'✓' if profile.H is not None else '✗'}] ({profile.profile_id})")
            self.combo_calibration.addItem(label, profile.profile_id)

        idx = self.combo_calibration.findData(binding_id) if binding_id else -1
        if idx < 0 and self.controller.active_profile is not None:
            idx = self.combo_calibration.findData(self.controller.active_profile.profile_id)
        if idx < 0:
            if self.latest_frame is not None:
                fh, fw = self.latest_frame.shape[:2]
            else:
                fw = int(self.controller.camera_config.get("resolution_w", 3840))
                fh = int(self.controller.camera_config.get("resolution_h", 2160))
            best = self.controller.find_best_profile(fw, fh)
            if best is not None:
                idx = self.combo_calibration.findData(best.profile_id)
        if idx >= 0:
            self.combo_calibration.setCurrentIndex(idx)
        self.combo_calibration.blockSignals(False)
        self._sync_program_calibration_state()
        sel = self._selected_calibration_profile()
        if sel is not None:
            self.controller.set_active_profile(sel)

    def _sync_program_calibration_state(self):
        binding_id = self.current_registration.get("calibration_profile_id") if self.current_registration else None
        if binding_id:
            idx = self.combo_calibration.findData(binding_id)
            if idx >= 0:
                self.combo_calibration.blockSignals(True)
                self.combo_calibration.setCurrentIndex(idx)
                self.combo_calibration.blockSignals(False)
                self.btn_bind_calibration.setText("Rebind Program")
            else:
                self.btn_bind_calibration.setText("Repair Binding")
        else:
            self.btn_bind_calibration.setText("Bind to Program")
        self._update_active_calibration()

    def _selected_calibration_profile(self):
        profile_id = self.combo_calibration.currentData()
        return self.controller.calibration.load_profile(profile_id) if profile_id else None

    @staticmethod
    def _calibration_fingerprint(profile):
        payload = {
            "profile_id": profile.profile_id,
            "height_label": profile.height_label,
            "resolution_w": profile.resolution_w,
            "resolution_h": profile.resolution_h,
            "camera_matrix": profile.camera_matrix,
            "dist_coeffs": profile.dist_coeffs,
            "H": profile.H,
            "coordinate_domain": getattr(profile, "coordinate_domain", "unknown"),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _on_calibration_selection_changed(self):
        prof = self._selected_calibration_profile()
        self.controller.set_active_profile(prof)
        self._update_live_telemetry_bar()

    def _bind_calibration_to_registration(self):
        if not self.current_registration or self.current_registration_path is None:
            QMessageBox.warning(self, "No Program", "Load a Registration JSON first.")
            return
        profile = self._selected_calibration_profile()
        if profile is None:
            QMessageBox.warning(self, "No Calibration", "Select a calibration profile.")
            return
        old_id = self.current_registration.get("calibration_profile_id")
        if old_id and old_id != profile.profile_id:
            answer = QMessageBox.question(self, "Rebind Program Calibration",
                "This Registration JSON is already bound to another calibration. Replace the binding?",
                QMessageBox.Yes | QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.current_registration["schema_version"] = max(
            int(self.current_registration.get("schema_version", 1)), 5
        )
        self.current_registration["calibration_profile_id"] = profile.profile_id
        self.current_registration["calibration_binding"] = {
            "profile_id": profile.profile_id,
            "height_label": profile.height_label,
            "resolution_w": profile.resolution_w,
            "resolution_h": profile.resolution_h,
            "coordinate_domain": profile.coordinate_domain,
            "fingerprint": self._calibration_fingerprint(profile),
            "bound_at": datetime.now().isoformat(timespec="seconds"),
        }
        import shutil
        backup_path = self.current_registration_path.with_name(
            f"{self.current_registration_path.name}.{datetime.now():%Y%m%d_%H%M%S}.bak"
        )
        shutil.copy2(self.current_registration_path, backup_path)
        self.current_registration_path.write_text(
            self.controller.format_registration_json(self.current_registration),
            encoding="utf-8",
        )
        self.controller.set_active_profile(profile)
        self.lbl_plate_status.setText(
            f"{self.current_registration.get('plate_name', self.current_registration_path.stem)} | "
            f"Locked: {profile.height_label} @ {profile.resolution_w}×{profile.resolution_h}")
        self._update_live_telemetry_bar()
        QMessageBox.information(self, "Calibration Bound",
                                f"Registration JSON is now bound to profile {profile.profile_id}.")

    def _get_program_calibration(self, show_error=True):
        """The program's calibration profile, taken as it is.

        A scale-only profile (hasil kalibrasi simple) is complete for
        this app's measurement flow; K, D, and H are not required.
        Falls back to the currently selected profile when the
        registration has no binding yet.
        """
        profile = None
        if self.current_registration:
            profile_id = self.current_registration.get("calibration_profile_id")
            if profile_id:
                profile = self.controller.calibration.load_profile(profile_id)
        if profile is None:
            profile = self._selected_calibration_profile()
        if profile is None and show_error:
            QMessageBox.critical(self, "Calibration Missing",
                "Pilih profil kalibrasi dulu (profil skala dari kalibrasi simple sudah cukup).")
        return profile

    def _update_active_calibration(self):
        if self.latest_frame is not None:
            h, w = self.latest_frame.shape[:2]
        else:
            w = int(self.controller.camera_config.get("resolution_w", 3840))
            h = int(self.controller.camera_config.get("resolution_h", 2160))
        self.lbl_active_res.setText(f"{w}×{h}")
        self._update_live_telemetry_bar()

    def _on_model_changed(self):
        self.controller.save_session_state(last_model=self.combo_model.currentText())
        self._update_live_telemetry_bar()
        self._maybe_prepare_model()

    def _maybe_prepare_model(self):
        """Selecting an official SR model downloads its repo + weights
        once (engine cache) in a background thread, so the first
        Inspect does not stall on the download. Failures are shown
        with the engine's own reason (e.g. a dead weights host)."""
        self._start_prepare(self.combo_model.currentText())

    def _start_prepare(self, name):
        from core.sr_inference import OFFICIAL_MODELS
        if name not in OFFICIAL_MODELS or name in self._prepared_models:
            return False
        if self._prepare_thread is not None and self._prepare_thread.isRunning():
            return False
        self.lbl_stats_summary.setText(
            f"Menyiapkan model {name}: mengunduh repo + bobot resmi "
            f"(sekali saja, sesudah ini dari cache)..."
        )
        self.lbl_grid_status.setText(
            f"Menyiapkan model {name}: mengunduh repo + bobot resmi..."
        )
        thread = _PrepareModelThread(self.controller.sr, name, self)
        thread.done.connect(self._on_prepare_done)
        thread.failed.connect(self._on_prepare_failed)
        self._prepare_thread = thread
        thread.start()
        return True

    def _on_prepare_done(self, name):
        self._prepared_models.add(name)
        self.lbl_stats_summary.setText(f"Model {name} siap dipakai (bobot sudah di cache).")
        self._continue_pending_grid()

    def _on_prepare_failed(self, name, err):
        self.lbl_stats_summary.setText(f"Model {name} GAGAL disiapkan.")
        if self._pending_grid_args is not None:
            # Grid mode: one dead model must not kill the whole
            # matrix. Skip it, note it, and keep preparing the rest;
            # the grid then runs with the models that did prepare.
            self._pending_grid_args["failed"].append((name, err))
            self.lbl_grid_status.setText(
                f"Model {name} gagal disiapkan, dilewati. Lanjut model berikutnya..."
            )
            self._continue_pending_grid()
            return
        QMessageBox.warning(
            self, "Model Tidak Bisa Disiapkan",
            f"Model {name} gagal diunduh/disiapkan:\n\n{err[-1500:]}\n\n"
            "Model ini tidak akan jalan sampai penyebabnya beres. "
            "Pilih RAW/Bicubic atau model lain untuk tetap mengukur.",
        )

    def _continue_pending_grid(self):
        """After a prepare finishes, prepare the next missing grid
        model or start the pending grid run."""
        if self._pending_grid_args is None:
            return
        from core.sr_inference import OFFICIAL_MODELS
        failed_names = {n for n, _e in self._pending_grid_args["failed"]}
        missing = [
            m for m in self._pending_grid_args["sel_mods"]
            if m in OFFICIAL_MODELS and m not in self._prepared_models
            and m not in failed_names
        ]
        if missing:
            if not self._start_prepare(missing[0]):
                # a prepare is already running; its done handler
                # will call back into this method
                return
            return
        args = self._pending_grid_args
        self._pending_grid_args = None
        failed = args.pop("failed")
        usable = [m for m in args["sel_mods"] if m not in failed_names]
        if not usable:
            self.btn_run_grid.setEnabled(True)
            self.btn_cancel_grid.setEnabled(False)
            self.progress_bar.setVisible(False)
            detail = "\n\n".join(
                f"{n}:\n{e[-600:]}" for n, e in failed
            )
            self.lbl_grid_status.setText(
                "Grid dibatalkan: semua model gagal disiapkan."
            )
            QMessageBox.warning(
                self, "Semua Model Gagal Disiapkan",
                "Tidak ada model yang berhasil disiapkan, grid dibatalkan.\n\n"
                + detail,
            )
            return
        args["sel_mods"] = usable
        self._start_grid_worker(**args)
        if failed:
            skipped = ", ".join(n for n, _e in failed)
            self.lbl_grid_status.setText(
                f"Grid jalan tanpa: {skipped} (gagal disiapkan, dilewati)."
            )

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
        method_name = self.combo_method.currentText() or "LS_KONTUR"
        self.lbl_tele_method.setText(f"Metode: {method_name}")

        profile_id = self.current_registration.get("calibration_profile_id") if self.current_registration else None
        bound_prof = self.controller.calibration.load_profile(profile_id) if profile_id else None
        sel_prof = self._selected_calibration_profile()
        if bound_prof is not None and sel_prof is not None and bound_prof.profile_id == sel_prof.profile_id:
            self.lbl_tele_calib.setText(f"Calib: LOCKED {bound_prof.height_label} @ {bound_prof.resolution_w}×{bound_prof.resolution_h}")
        elif sel_prof is not None and self.controller.is_profile_usable(sel_prof):
            self.lbl_tele_calib.setText(f"Calib: {sel_prof.height_label} @ {sel_prof.resolution_w}×{sel_prof.resolution_h} (active)")
        elif bound_prof is not None:
            self.lbl_tele_calib.setText(f"Calib: LOCKED {bound_prof.height_label} @ {bound_prof.resolution_w}×{bound_prof.resolution_h}")
        else:
            self.lbl_tele_calib.setText("Calib: ⚠ None")

        tol = self.spin_tolerance.value()
        self.lbl_tele_tol.setText(f"Tol: ±{tol:.3f} mm")

    # ─────────────────────────────────────────────────────────────────
    # Single Run Inspection
    # ─────────────────────────────────────────────────────────────────
    def _resolve_scale(self):
        """Return (scale_mm_per_px, profile, note) for the selected profile.

        Prefers the profile's stored simple scale; falls back to a
        local scale derived from its planar homography H at the frame
        centre. When the measured image's resolution differs from the
        profile's, the scale is adjusted by the resolution ratio (the
        same full frame read out at a different size, e.g. a 3072x4096
        DNG against a profile made at 6144x8192); the adjustment is
        reported in the note, never applied silently.
        """
        prof = self._selected_calibration_profile()
        if prof is None and self.current_registration:
            bound_id = self.current_registration.get("calibration_profile_id")
            if bound_id:
                prof = self.controller.calibration.load_profile(bound_id)
        if prof is None:
            return None, None, ""
        scale = None
        if getattr(prof, "scale_mm_per_px", 0.0):
            scale = float(prof.scale_mm_per_px)
        else:
            H = self.controller.calibration.get_H(prof)
            if H is not None:
                H = np.asarray(H, dtype=np.float64).reshape(3, 3)
                if self.latest_frame is not None:
                    fh, fw = self.latest_frame.shape[:2]
                else:
                    fw, fh = prof.resolution_w, prof.resolution_h
                centre = np.array([fw / 2.0, fh / 2.0])
                probe = np.array(
                    [[centre], [centre + (10.0, 0.0)], [centre + (0.0, 10.0)]],
                    dtype=np.float32,
                )
                mm = cv2.perspectiveTransform(probe, H.astype(np.float32)).reshape(-1, 2)
                scale = 0.5 * (
                    float(np.linalg.norm(mm[1] - mm[0])) / 10.0
                    + float(np.linalg.norm(mm[2] - mm[0])) / 10.0
                )
                if scale <= 0:
                    scale = None
        if scale is None:
            return None, prof, ""
        note = ""
        if self.latest_frame is not None and prof.resolution_w:
            fh, fw = self.latest_frame.shape[:2]
            if (fw, fh) != (prof.resolution_w, prof.resolution_h):
                ratio = prof.resolution_w / float(fw)
                scale = scale * ratio
                note = (f"Skala profil {prof.resolution_w}x{prof.resolution_h} "
                        f"disesuaikan ke resolusi gambar {fw}x{fh} (x{ratio:.3f})")
        return scale, prof, note

    def inspect_current_frame(self):
        """Measurement flow: detect plate, match its orientation with
        the master, match hole IDs, then per hole: crop the detected
        circle, enhance the crop with the selected SR model, pick the
        edge with the selected method, and read the diameter.
        """
        # Cycle time (CT): dihitung dari INSPECT ditekan sampai hasil
        # tampil, ditampilkan di ringkasan akhir.
        t0 = time.perf_counter()
        if self.latest_frame is None:
            QMessageBox.warning(
                self, "No Image",
                "Camera feed is not running and no file image is selected.",
            )
            return
        if not self.current_registration:
            QMessageBox.warning(
                self, "No Plate Registration",
                "Please load a Plate Registration JSON first before inspecting.",
            )
            return

        model_name = self.combo_model.currentText()
        method = self.combo_method.currentText()
        tolerance = self.spin_tolerance.value()

        # Jangan mulai inspeksi selagi thread prepare model masih
        # jalan: engine dipakai bergantian (lihat _ENGINE_LOCK di
        # core/sr_engine/runner.py). Tanpa guard ini, thread utama
        # akan diam menunggu lock dan UI membeku sampai prepare selesai.
        from core.sr_inference import OFFICIAL_MODELS
        if (
            model_name in OFFICIAL_MODELS
            and self._prepare_thread is not None
            and self._prepare_thread.isRunning()
        ):
            QMessageBox.warning(
                self, "Model Sedang Disiapkan",
                f"Model {model_name} masih disiapkan di latar "
                "(unduh repo + bobot). Tunggu sampai status berubah "
                "jadi siap, lalu tekan INSPECT lagi.",
            )
            return

        scale, prof, scale_note = self._resolve_scale()
        if scale is None:
            QMessageBox.critical(
                self, "Calibration Missing",
                "Profil kalibrasi terpilih tidak punya skala mm/px. Buat "
                "kalibrasi simple (multi foto) di halaman Calibration, "
                "atau pilih profil planar yang memiliki H.",
            )
            return

        frame = self.latest_frame.copy()
        annotated = frame.copy()
        img_h, img_w = frame.shape[:2]
        reg = self.current_registration
        cfg = reg.get("detection_parameters", {})
        min_area = float(cfg.get("min_area", 30.0))
        max_area = float(cfg.get("max_area", 2000000.0))

        detection = detect_plate_and_holes(frame, min_area=min_area, max_area=max_area)
        if not detection["holes"]:
            QMessageBox.warning(
                self, "Detection Failed",
                detection["error"] or "Tidak ada lubang terdeteksi pada gambar ini.",
            )
            return

        # ── Orientation + ID matching against the master ────────────
        assignments = None
        match_note = ""
        ambiguous = False
        if reg.get("canonical") and reg.get("canonical_size") \
                and detection["plate_contour"] is not None:
            W, H = (int(v) for v in reg["canonical_size"])
            warped, M, _ = rectify_plate(
                frame, detection["plate_contour"], out_size=(W, H)
            )
            if warped is not None:
                aligned = detect_holes_rectified(warped, min_area, max_area)
                canon = assign_ids_canonical(reg, aligned, W, H)
                transferred = transfer_ids_to_live(
                    reg, canon, M, detection["holes"]
                )
                if transferred is not None:
                    assignments = transferred["assignments"]
                    match_note = transferred["message"]
                    ambiguous = bool(transferred["ambiguous"])
        if assignments is None:
            res = assign_registered_ids(reg, detection)
            assignments = res["assignments"]
            match_note = res["message"]
            ambiguous = bool(res["ambiguous"])

        matched_n = sum(1 for a in assignments if a["live_index"] is not None)
        if matched_n == 0:
            QMessageBox.warning(
                self, "Registration Matching Failed",
                f"{match_note} Tidak ada ID yang terpasang; pengukuran dibatalkan.",
            )
            return
        if ambiguous:
            reply = QMessageBox.question(
                self, "Orientasi Ambigu",
                f"{match_note}\n\nOrientasi plat tidak dapat ditentukan "
                "secara unik dari pola lubangnya, jadi pemasangan ID bisa "
                "tertukar. Tetap lanjutkan pengukuran?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        # ── Batch SR: one engine run for ALL crops ─────────────────
        # (Previously apply_sr ran per crop: for official models that
        # meant one engine subprocess per hole.)
        crop_boxes = {}
        crops_in = {}
        for entry in assignments:
            if entry["live_index"] is None:
                continue
            blob = detection["holes"][entry["live_index"]]
            bcx, bcy = map(float, blob["center"])
            brad = max(5.0, float(blob["radius"]))
            margin = brad * 1.6 + 10.0
            bx1 = max(0, int(np.floor(bcx - margin)))
            by1 = max(0, int(np.floor(bcy - margin)))
            bx2 = min(img_w, int(np.ceil(bcx + margin)))
            by2 = min(img_h, int(np.ceil(bcy + margin)))
            crop0 = frame[by1:by2, bx1:bx2]
            if crop0.size and crop0.shape[0] >= 10 and crop0.shape[1] >= 10:
                crop_boxes[entry["hole_id"]] = (bx1, by1, crop0)
                crops_in[entry["hole_id"]] = crop0
        sr_crops = {}
        if crops_in:
            self.progress_inspect.setVisible(True)
            self.progress_inspect.setRange(0, 100)
            self.progress_inspect.setValue(5)
            self.progress_inspect.setFormat("Menjalankan SR… %p%")
            self.lbl_stats_summary.setText("Menjalankan SR…")
            QApplication.processEvents()
            try:
                sr_crops = self.controller.sr.apply_sr_batch(crops_in, model_name)
            except Exception as exc:
                self.progress_inspect.setVisible(False)
                QMessageBox.critical(
                    self, "SR Gagal",
                    f"Model {model_name} gagal jalan:\n\n{str(exc)[-1500:]}\n\n"
                    "Pengukuran dibatalkan, TIDAK diganti RAW diam diam.",
                )
                return
            self.progress_inspect.setValue(25)
            self.progress_inspect.setFormat("Mengukur lubang… %p%")
            self.lbl_stats_summary.setText("Mengukur lubang…")
            QApplication.processEvents()

        # ── Per hole: SR crop -> edge method -> measure ─────────────
        meas_list = []
        deltas = []
        invalid_count = 0
        # Alasan gagal per lubang (sebelumnya hanya tercetak di console,
        # sehingga pengguna tidak tahu kenapa dari UI).
        fail_reasons = {}
        hole_tol_map = {
            h.get("hole_id"): h.get("tolerance_mm")
            for h in reg.get("holes", [])
            if h.get("hole_id")
        }

        n_holes = len(assignments)
        for _idx, entry in enumerate(assignments):
            hid = entry["hole_id"]
            hname = entry["name"]
            nom = float(entry["nominal_mm"] or 10.0)
            blob = (
                detection["holes"][entry["live_index"]]
                if entry["live_index"] is not None else None
            )
            measured_d_mm = 0.0
            valid_measurement = False

            if blob is not None:
                raw_cx, raw_cy = map(float, blob["center"])
                size_px = float(blob["size"])
                raw_radius = max(5.0, float(blob["radius"]))
            else:
                pc = entry["projected_center"] or (0.0, 0.0)
                raw_cx, raw_cy = float(pc[0]), float(pc[1])
                size_px = 0.0
                raw_radius = 10.0

            if blob is not None and hid in sr_crops:
                x1, y1, crop = crop_boxes[hid]
                sr_crop = sr_crops[hid]
                if True:
                    try:
                        pass  # sr_crop computed in the batch step above
                        factor = sr_crop.shape[1] / float(crop.shape[1])
                        from core.stage4_battery import BATTERY_METHODS as _BATT3
                        if method in _BATT3:
                            gray_b = (
                                cv2.cvtColor(sr_crop, cv2.COLOR_BGR2GRAY)
                                if sr_crop.ndim == 3 else sr_crop
                            )
                            from core.stage4_battery import measure_battery
                            batt = measure_battery(gray_b, factor, scale / factor)
                            d_batt = batt[method][0]
                            if np.isfinite(d_batt) and d_batt > 0:
                                measured_d_mm = float(d_batt) / factor * scale
                                valid_measurement = measured_d_mm > 0.0
                        elif method.startswith("MIC"):
                            # factor diteruskan supaya kernel blur/close
                            # dan min-area di-scale (temuan FASE 5).
                            res_mic = measure_hole_mic(sr_crop, factor=factor)
                            if "diameter_px" in res_mic:
                                measured_d_mm = (
                                    float(res_mic["diameter_px"]) / factor * scale
                                )
                                valid_measurement = measured_d_mm > 0.0
                        else:  # Fit LS (kontur)
                            gray_crop = (
                                cv2.cvtColor(sr_crop, cv2.COLOR_BGR2GRAY)
                                if sr_crop.ndim == 3 else sr_crop
                            )
                            _, binary_crop = cv2.threshold(
                                gray_crop, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
                            )
                            best_cnt = find_best_hole_contour(
                                binary_crop,
                                # Luas tumbuh dengan kuadrat faktor SR,
                                # jadi min-area ikut di-scale (30 -> 480
                                # pada 4x), kalau tidak kontur SR yang
                                # valid bisa terbuang.
                                min_area=30.0 * factor * factor,
                                expected_center=(
                                    (raw_cx - x1) * factor, (raw_cy - y1) * factor
                                ),
                                expected_diameter=size_px * factor,
                            )
                            if best_cnt is not None:
                                fit = fit_circle_least_squares(
                                    best_cnt.reshape(-1, 2).astype(np.float64)
                                )
                                if fit is not None and np.isfinite(fit["diameter"]):
                                    measured_d_mm = (
                                        float(fit["diameter"]) / factor * scale
                                    )
                                    valid_measurement = measured_d_mm > 0.0
                    except Exception as exc:
                        # Simpan alasannya untuk ditampilkan di UI
                        # (sebelumnya hanya tercetak di console).
                        fail_reasons[hid] = str(exc)
                        print(f"[Inspection] {hid} failed: {exc}")

            # Progress per lubang + beri kesempatan UI menggambar ulang.
            if n_holes:
                self.progress_inspect.setValue(
                    25 + int(75 * (_idx + 1) / max(1, n_holes))
                )
                self.progress_inspect.setFormat(f"Mengukur {hid}… %p%")
                QApplication.processEvents()

            if valid_measurement:
                delta_d = measured_d_mm - nom
                deltas.append(delta_d)
                hole_tol = float(hole_tol_map.get(hid) or tolerance)
                status = "PASS" if abs(delta_d) <= hole_tol else "FAIL"
                status_color = (0, 220, 90) if status == "PASS" else (0, 0, 255)
                label = f"{hname}: {measured_d_mm:.3f} mm (d{delta_d:+.3f})"
            else:
                delta_d = float("nan")
                status = "INVALID"
                status_color = (0, 165, 255)
                invalid_count += 1
                label = f"{hname}: INVALID"

            cv2.circle(
                annotated, (int(round(raw_cx)), int(round(raw_cy))),
                int(round(raw_radius)), status_color, 2,
            )
            cv2.circle(
                annotated, (int(round(raw_cx)), int(round(raw_cy))),
                3, status_color, -1,
            )
            cv2.putText(
                annotated, label,
                (int(round(raw_cx - raw_radius)), int(round(raw_cy + raw_radius + 22))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2,
            )

            meas_list.append(HoleMeasurement(
                hole_id=hid,
                hole_name=hname,
                nominal_mm=nom,
                measured_mm=measured_d_mm,
                delta_mm=delta_d,
                center_x_px=raw_cx,
                center_y_px=raw_cy,
                diameter_px=size_px,
                status=status,
                binarization_method="—",
                subpixel_method=method,
            ))

        self.table_live.setRowCount(len(meas_list))
        for r, hm in enumerate(meas_list):
            self.table_live.setItem(r, 0, QTableWidgetItem(hm.hole_id))
            self.table_live.setItem(r, 1, QTableWidgetItem(f"{hm.nominal_mm:.3f}"))
            self.table_live.setItem(r, 2, QTableWidgetItem(
                f"{hm.measured_mm:.3f}" if hm.status != "INVALID" else "INVALID"
            ))
            self.table_live.setItem(r, 3, QTableWidgetItem(
                f"{hm.delta_mm:+.3f}" if np.isfinite(hm.delta_mm) else "—"
            ))
            self.table_live.setItem(r, 4, QTableWidgetItem(model_name))
            self.table_live.setItem(r, 5, QTableWidgetItem(method))
            self.table_live.setItem(r, 6, QTableWidgetItem(
                prof.height_label if prof is not None else "—"
            ))
            st_item = QTableWidgetItem(hm.status)
            st_item.setForeground(
                Qt.darkGreen if hm.status == "PASS"
                else (Qt.darkYellow if hm.status == "INVALID" else Qt.red)
            )
            self.table_live.setItem(r, 7, st_item)

        self.last_annotated_frame = annotated
        self.camera.set_frame(annotated)

        # Selesai: sembunyikan progress + hitung cycle time (CT).
        ct_s = time.perf_counter() - t0
        ct_text = f" | CT: {ct_s:.1f} dtk"
        self.progress_inspect.setVisible(False)

        # Alasan gagal paling umum (untuk ringkasan + popup bila semua gagal).
        top_reason = ""
        if fail_reasons:
            from collections import Counter
            top_reason = Counter(fail_reasons.values()).most_common(1)[0][0]

        if deltas:
            bias = float(np.mean(deltas))
            mae = float(np.mean(np.abs(deltas)))
            sd = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
            max_ae = float(np.max(np.abs(deltas)))
            if self.controller.is_research_mode():
                self.lbl_stats_summary.setText(
                    f"{match_note}{' | ' + scale_note if scale_note else ''} | Valid: {len(deltas)}/{len(meas_list)} | "
                    f"Bias: {bias:+.4f} mm | MAE: {mae:.4f} mm | "
                    f"SD: {sd:.4f} mm | MaxAE: {max_ae:.4f} mm{ct_text}"
                )
            else:
                pass_n = sum(1 for hm in meas_list if hm.status == "PASS")
                fail_n = len(meas_list) - pass_n
                if fail_n == 0:
                    self.lbl_stats_summary.setText(f"✓ ALL PASS — {pass_n}/{len(meas_list)} holes within ±{tolerance:.3f} mm{ct_text}")
                    self.lbl_stats_summary.setStyleSheet("font-weight:800;color:#065F46;background:#D1FAE5;padding:6px 14px;border-radius:6px;")
                else:
                    self.lbl_stats_summary.setText(f"✗ FAIL — {fail_n}/{len(meas_list)} holes out of ±{tolerance:.3f} mm tolerance{ct_text}")
                    self.lbl_stats_summary.setStyleSheet("font-weight:800;color:#991B1B;background:#FEE2E2;padding:6px 14px;border-radius:6px;")
        else:
            bias = mae = sd = max_ae = 0.0
            # Semua lubang INVALID: tampilkan merah mencolok + alasan
            # gagalnya, supaya pengguna langsung tahu dari UI (bukan
            # cuma dari console). Alasan paling umum ditampilkan.
            self.lbl_stats_summary.setText(
                f"✗ GAGAL — Valid: 0/{len(meas_list)} | No valid hole measurements"
                f"{' | ' + top_reason if top_reason else ''}{ct_text}"
            )
            self.lbl_stats_summary.setStyleSheet("font-weight:800;color:#991B1B;background:#FEE2E2;padding:6px 14px;border-radius:6px;")

        run_id = f"RUN_{uuid.uuid4().hex[:8].upper()}"
        plate_id = reg.get("registration_id", "PLATE_01")
        plate_name = reg.get("plate_name", plate_id)

        run = MeasurementRun(
            run_id=run_id,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            plate_id=plate_id,
            plate_name=plate_name,
            model=model_name,
            binarization_method="—",
            subpixel_method=method,
            resolution=f"{img_w}x{img_h}",
            height_profile=prof.height_label if prof is not None else "—",
            calibration_profile_id=prof.profile_id if prof is not None else "",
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
        self.tab_results.setCurrentIndex(0)

        if invalid_count:
            reasons = "; ".join(
                f"{hid}: {reason}"
                for hid, reason in list(fail_reasons.items())[:5]
            )
            self.lbl_stats_summary.setToolTip(
                f"{invalid_count} hole(s) were marked INVALID. "
                "No registration-size fallback was used. "
                f"Penyebab: {reasons}" if reasons else
                f"{invalid_count} hole(s) were marked INVALID. "
                "No registration-size fallback was used."
            )
            if invalid_count == len(meas_list) and meas_list:
                # Semua gagal: pastikan pengguna melihatnya, jangan
                # hanya lewat label/tooltip.
                QMessageBox.warning(
                    self, "Inspection Gagal",
                    f"Semua {len(meas_list)} lubang gagal diukur (INVALID).\n\n"
                    f"Penyebab: {top_reason if top_reason else 'tidak diketahui'}\n\n"
                    "Periksa pencahayaan / posisi plat, lalu tekan INSPECT lagi.",
                )

    # ─────────────────────────────────────────────────────────────────
    # Combinatorial Grid Search Experiment Runner
    # ─────────────────────────────────────────────────────────────────
    def run_grid_search_experiment(self):
        """Start the grid worker: selected models x stage-4 battery methods."""
        if self.latest_frame is None:
            QMessageBox.warning(self, "No Image", "Belum ada gambar. Muat foto dari tree atau nyalakan kamera.")
            return
        if not self.current_registration:
            QMessageBox.warning(self, "No Plate", "Please load a Plate Registration JSON first.")
            return

        sel_methods = [n for n, c in self.chk_methods4.items() if c.isChecked()]
        sel_mods = [n for n, c in self.chk_models.items() if c.isChecked()]
        if not sel_methods:
            QMessageBox.warning(self, "Checklist Incomplete", "Pilih minimal 1 metode Tahap 4.")
            return
        if not sel_mods:
            QMessageBox.warning(self, "Checklist Incomplete", "Pilih minimal 1 model SR.")
            return

        scale, prof, _note = self._resolve_scale()
        if scale is None:
            QMessageBox.critical(
                self, "Calibration Missing",
                "Profil kalibrasi terpilih tidak punya skala mm/px.",
            )
            return

        self.btn_run_grid.setEnabled(False)
        self.btn_cancel_grid.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.table_grid_matrix.setRowCount(0)
        self.grid_runs_history.clear()

        args = dict(
            sel_methods=sel_methods, sel_mods=sel_mods,
            scale=scale, prof=prof,
        )
        from core.sr_inference import OFFICIAL_MODELS
        missing = [
            m for m in sel_mods
            if m in OFFICIAL_MODELS and m not in self._prepared_models
        ]
        if missing:
            # Download the checked models' weights FIRST (visible in
            # the status line), then start the grid automatically.
            # "failed" belongs only to this prepare chain (its
            # _continue_pending_grid pops it before starting the
            # worker); the direct call below must never carry it,
            # because _start_grid_worker does not accept it.
            args["failed"] = []
            self._pending_grid_args = args
            self.lbl_grid_status.setText(
                f"Menyiapkan {len(missing)} model dulu: " + ", ".join(missing)
            )
            if not self._start_prepare(missing[0]):
                self._continue_pending_grid()
            return
        self._start_grid_worker(**args)

    def _start_grid_worker(self, sel_methods, sel_mods, scale, prof):
        self.grid_worker = GridSearchWorker(
            frame=self.latest_frame.copy(),
            registration=self.current_registration,
            scale_mm_per_px=scale,
            height_label=prof.height_label if prof is not None else "",
            calibration_profile_id=prof.profile_id if prof is not None else "",
            selected_methods=sel_methods,
            selected_models=sel_mods,
            tolerance=self.spin_tolerance.value(),
            sr_controller=self.controller.sr,
            storage=self.controller.storage,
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
            self.table_grid_matrix.setItem(rank - 1, 2, QTableWidgetItem(r.subpixel_method))
            self.table_grid_matrix.setItem(rank - 1, 3, QTableWidgetItem(str(tot_count)))
            self.table_grid_matrix.setItem(rank - 1, 4, QTableWidgetItem(f"{r.bias_mm:+.4f}"))

            item_mae = QTableWidgetItem(f"{r.mae_mm:.4f}")
            if r.mae_mm <= 0.05:
                item_mae.setForeground(Qt.darkGreen)
            self.table_grid_matrix.setItem(rank - 1, 5, item_mae)

            self.table_grid_matrix.setItem(rank - 1, 6, QTableWidgetItem(f"{r.sd_mm:.4f}"))
            self.table_grid_matrix.setItem(rank - 1, 7, QTableWidgetItem(f"{r.max_ae_mm:.4f}"))

            item_pass = QTableWidgetItem(f"{pass_rate:.1f}% ({pass_count}/{tot_count})")
            item_pass.setForeground(Qt.darkGreen if pass_rate >= 80.0 else (Qt.red if pass_rate < 50.0 else Qt.darkYellow))
            self.table_grid_matrix.setItem(rank - 1, 8, item_pass)

    def _on_grid_finished_all(self, all_runs: List[MeasurementRun], csv_path: str):
        self.last_grid_csv_path = csv_path
        model_errors = list(
            getattr(self.grid_worker, "model_errors", []) or []
        )
        self._on_grid_cleanup()
        self._refresh_history_filters()
        if model_errors:
            self.lbl_grid_status.setText(
                f"⚠ Completed {len(all_runs)} combinations, "
                f"{len(model_errors)} model(s) FAILED. Saved to: {Path(csv_path).name}"
            )
            QMessageBox.warning(
                self, "Grid Search Finished (Some Models Failed)",
                f"Completed {len(all_runs)} algorithm combinations, but "
                f"{len(model_errors)} model(s) failed and were skipped:\n\n"
                + "\n".join(model_errors)
                + f"\n\nResults exported to:\n{csv_path}"
            )
            return
        self.lbl_grid_status.setText(f"✓ Completed {len(all_runs)} combinations. Saved to: {Path(csv_path).name}")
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
        self._maybe_prepare_model()
        self._refresh_models_list()
        self._refresh_plates_list()
        self._refresh_calibration_profiles()
        self._refresh_history_filters()
        self._update_live_telemetry_bar()
