import os
import uuid
import hashlib
import json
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

        # ── Far left: folder image tree (camera alternative) ─────
        tree_frame = QFrame()
        tree_frame.setObjectName("panel")
        tree_layout = QVBoxLayout(tree_frame)
        tree_layout.setContentsMargins(10, 10, 10, 10)
        tree_layout.setSpacing(8)
        lbl_tree = QLabel("FOLDER GAMBAR")
        lbl_tree.setObjectName("section")
        tree_layout.addWidget(lbl_tree)
        self.btn_load_folder = QPushButton("📁 Muat Folder…")
        self.btn_load_folder.setObjectName("secondary")
        self.btn_load_folder.clicked.connect(self._load_image_folder)
        tree_layout.addWidget(self.btn_load_folder)
        self.btn_camera_mode = QPushButton("📷 Mode Kamera")
        self.btn_camera_mode.setObjectName("secondary")
        self.btn_camera_mode.clicked.connect(self._back_to_camera)
        tree_layout.addWidget(self.btn_camera_mode)
        self.tree_images = QTreeWidget()
        self.tree_images.setHeaderLabel("Klik gambar untuk membuka")
        self.tree_images.itemClicked.connect(self._on_tree_item_clicked)
        tree_layout.addWidget(self.tree_images, 1)
        self.lbl_file_status = QLabel("Sumber: kamera")
        self.lbl_file_status.setWordWrap(True)
        self.lbl_file_status.setObjectName("muted")
        tree_layout.addWidget(self.lbl_file_status)
        root.addWidget(tree_frame, 2)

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
        row_s2.addWidget(QLabel("Metode Ukur:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(MEASURE_METHODS)
        row_s2.addWidget(self.combo_method, 1)
        bs_layout.addLayout(row_s2)

        ts_layout.addWidget(box_single)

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
        self._refresh_calibration_profiles()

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
        if self.use_file_image:
            return  # a picked file, not the camera, owns the view
        self.latest_frame = frame
        if self.last_annotated_frame is None:
            self.camera.set_frame(frame)

    # ─────────────────────────────────────────────────────────────────
    # Folder image tree
    # ─────────────────────────────────────────────────────────────────
    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def _load_image_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Pilih Folder Gambar")
        if not folder:
            return
        root_path = Path(folder)
        self.tree_images.clear()
        root_item = QTreeWidgetItem(self.tree_images, [root_path.name])
        root_item.setData(0, Qt.UserRole, str(root_path))
        count = 0
        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames.sort()
            rel = Path(dirpath).relative_to(root_path)
            parent_item = root_item
            if str(rel) != ".":
                parent_item = QTreeWidgetItem(root_item, [str(rel)])
                parent_item.setData(0, Qt.UserRole, str(dirpath))
            for name in sorted(filenames):
                if Path(name).suffix.lower() in self._IMG_EXTS:
                    item = QTreeWidgetItem(parent_item, [name])
                    item.setData(0, Qt.UserRole, str(Path(dirpath) / name))
                    count += 1
        self.tree_images.expandToDepth(1)
        self.lbl_file_status.setText(
            f"Folder: {root_path.name} ({count} gambar). Klik satu gambar "
            "untuk membukanya di tampilan tengah."
        )

    def _on_tree_item_clicked(self, item, column):
        path = item.data(0, Qt.UserRole)
        if not path or Path(path).is_dir():
            return
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Image Error", f"Tidak bisa membaca {path}")
            return
        self.use_file_image = True
        self.file_image_path = Path(path)
        self.latest_frame = image
        self.last_annotated_frame = None
        self.camera.set_frame(image)
        h, w = image.shape[:2]
        self.lbl_file_status.setText(f"Sumber: file {Path(path).name} ({w}x{h})")
        self._update_active_calibration()

    def _back_to_camera(self):
        self.use_file_image = False
        self.file_image_path = None
        self.last_annotated_frame = None
        self.lbl_file_status.setText("Sumber: kamera")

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
            self.current_registration = data
            self.current_registration_path = Path(path)
            self._refresh_calibration_profiles()
            pname = data.get("plate_name", Path(path).stem)
            holes_count = len(data.get("holes", []))
            binding_id = data.get("calibration_profile_id")
            bound = self.controller.calibration.load_profile(binding_id) if binding_id else None
            binding_text = (f"Locked: {bound.height_label} @ {bound.resolution_w}×{bound.resolution_h}"
                            if bound else ("INVALID calibration binding" if binding_id else "Calibration not bound"))
            self.lbl_plate_status.setText(f"✓ {pname} ({holes_count} holes) | {binding_text}")
            self._update_live_telemetry_bar()
            self._update_grid_combinations_count()
            QMessageBox.information(
                self, "Plate Loaded",
                f"Loaded registration '{pname}' with {holes_count} registered holes."
            )
        except Exception as exc:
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

    def _refresh_calibration_profiles(self):
        binding_id = self.current_registration.get("calibration_profile_id") if self.current_registration else None
        self.combo_calibration.blockSignals(True)
        self.combo_calibration.clear()
        for profile in self.controller.calibration.list_profiles():
            label = (f"{profile.height_label} @ {profile.resolution_w}×{profile.resolution_h} "
                     f"[K:{'✓' if profile.camera_matrix is not None else '✗'}, "
                     f"H:{'✓' if profile.H is not None else '✗'}] ({profile.profile_id})")
            self.combo_calibration.addItem(label, profile.profile_id)
        idx = self.combo_calibration.findData(binding_id) if binding_id else -1
        if idx >= 0:
            self.combo_calibration.setCurrentIndex(idx)
        self.combo_calibration.blockSignals(False)
        self._sync_program_calibration_state()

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
        self._update_live_telemetry_bar()

    def _bind_calibration_to_registration(self):
        if not self.current_registration or self.current_registration_path is None:
            QMessageBox.warning(self, "No Program", "Load a Registration JSON first.")
            return
        profile = self._selected_calibration_profile()
        if profile is None:
            QMessageBox.warning(self, "No Calibration", "Select a calibration profile.")
            return
        if profile.camera_matrix is None or profile.dist_coeffs is None or profile.H is None:
            QMessageBox.critical(self, "Incomplete Calibration", "Selected profile must contain K, D, and H.")
            return
        if getattr(profile, "coordinate_domain", "raw") != "undistorted":
            QMessageBox.critical(self, "Coordinate Domain Mismatch",
                                 "Selected H must map undistorted image coordinates.")
            return
        ref_res = self.current_registration.get("reference_resolution")
        if ref_res and tuple(ref_res) != (profile.resolution_w, profile.resolution_h):
            QMessageBox.critical(self, "Registration Resolution Mismatch",
                f"Registration reference is {ref_res[0]}×{ref_res[1]}, but calibration is "
                f"{profile.resolution_w}×{profile.resolution_h}. Re-register at the target resolution.")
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
            json.dumps(self.current_registration, indent=2), encoding="utf-8")
        self.controller.set_active_profile(profile)
        self.lbl_plate_status.setText(
            f"{self.current_registration.get('plate_name', self.current_registration_path.stem)} | "
            f"Locked: {profile.height_label} @ {profile.resolution_w}×{profile.resolution_h}")
        self._update_live_telemetry_bar()
        QMessageBox.information(self, "Calibration Bound",
                                f"Registration JSON is now bound to profile {profile.profile_id}.")

    def _get_program_calibration(self, show_error=True):
        if not self.current_registration:
            if show_error:
                QMessageBox.warning(self, "No Program", "Load a Registration JSON first.")
            return None
        profile_id = self.current_registration.get("calibration_profile_id")
        if not profile_id:
            if show_error:
                QMessageBox.critical(self, "Calibration Not Bound",
                    "Select a calibration profile and click 'Bind to Program' before inspection.")
            return None
        profile = self.controller.calibration.load_profile(profile_id)
        if profile is None or profile.camera_matrix is None or profile.dist_coeffs is None or profile.H is None:
            if show_error:
                QMessageBox.critical(self, "Calibration Missing/Incomplete",
                    f"Bound profile '{profile_id}' is missing or does not contain K, D, and H.")
            return None
        if getattr(profile, "coordinate_domain", "unknown") != "undistorted":
            if show_error:
                QMessageBox.critical(self, "Invalid Coordinate Domain",
                                     "Bound H must map undistorted image coordinates.")
            return None
        binding = self.current_registration.get("calibration_binding", {})
        expected_fingerprint = binding.get("fingerprint")
        if not expected_fingerprint or expected_fingerprint != self._calibration_fingerprint(profile):
            if show_error:
                QMessageBox.critical(
                    self, "Calibration Binding Changed",
                    "The bound calibration profile has changed since this program was bound. "
                    "Select it and explicitly rebind the Registration JSON."
                )
            return None
        ref_res = self.current_registration.get("reference_resolution")
        if ref_res and tuple(ref_res) != (profile.resolution_w, profile.resolution_h):
            if show_error:
                QMessageBox.critical(self, "Registration Resolution Mismatch",
                    "Registration reference resolution no longer matches its bound calibration.")
            return None
        frame_h, frame_w = self.latest_frame.shape[:2] if self.latest_frame is not None else (0, 0)
        if (frame_w, frame_h) != (profile.resolution_w, profile.resolution_h):
            if show_error:
                QMessageBox.critical(self, "Camera / Calibration Mismatch",
                    f"Program is locked to {profile.resolution_w}×{profile.resolution_h}, "
                    f"but actual frame is {frame_w}×{frame_h}.")
            return None
        self.controller.set_active_profile(profile)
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
        self._update_live_telemetry_bar()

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

        profile_id = self.current_registration.get("calibration_profile_id") if self.current_registration else None
        prof = self.controller.calibration.load_profile(profile_id) if profile_id else None
        if prof is not None:
            self.lbl_tele_calib.setText(f"Calib: LOCKED {prof.height_label} @ {prof.resolution_w}×{prof.resolution_h}")
        else:
            self.lbl_tele_calib.setText("Calib: ⚠ Program not bound")

        tol = self.spin_tolerance.value()
        self.lbl_tele_tol.setText(f"Tol: ±{tol:.3f} mm")

    # ─────────────────────────────────────────────────────────────────
    # Single Run Inspection
    # ─────────────────────────────────────────────────────────────────
    def _resolve_scale(self):
        """Return (scale_mm_per_px, profile) for the selected profile.

        Prefers the profile's stored simple scale; falls back to a
        local scale derived from its planar homography H at the frame
        centre. Returns (None, profile) when neither exists.
        """
        prof = self._selected_calibration_profile()
        if prof is None and self.current_registration:
            bound_id = self.current_registration.get("calibration_profile_id")
            if bound_id:
                prof = self.controller.calibration.load_profile(bound_id)
        if prof is None:
            return None, None
        if getattr(prof, "scale_mm_per_px", 0.0):
            return float(prof.scale_mm_per_px), prof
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
            if scale > 0:
                return scale, prof
        return None, prof

    def inspect_current_frame(self):
        """Measurement flow: detect plate, match its orientation with
        the master, match hole IDs, then per hole: crop the detected
        circle, enhance the crop with the selected SR model, pick the
        edge with the selected method, and read the diameter.
        """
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

        scale, prof = self._resolve_scale()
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

        # ── Per hole: crop -> SR -> edge method -> measure ──────────
        meas_list = []
        deltas = []
        invalid_count = 0

        for entry in assignments:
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

            if blob is not None:
                margin = raw_radius * 1.6 + 10.0
                x1 = max(0, int(np.floor(raw_cx - margin)))
                y1 = max(0, int(np.floor(raw_cy - margin)))
                x2 = min(img_w, int(np.ceil(raw_cx + margin)))
                y2 = min(img_h, int(np.ceil(raw_cy + margin)))
                crop = frame[y1:y2, x1:x2]
                if crop.size and crop.shape[0] >= 10 and crop.shape[1] >= 10:
                    try:
                        sr_crop = self.controller.sr.apply_sr(crop, model_name)
                        factor = sr_crop.shape[1] / float(crop.shape[1])
                        if method.startswith("MIC"):
                            res_mic = measure_hole_mic(sr_crop)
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
                                min_area=30.0,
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
                        print(f"[Inspection] {hid} failed: {exc}")

            if valid_measurement:
                delta_d = measured_d_mm - nom
                deltas.append(delta_d)
                status = "PASS" if abs(delta_d) <= tolerance else "FAIL"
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

        if deltas:
            bias = float(np.mean(deltas))
            mae = float(np.mean(np.abs(deltas)))
            sd = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
            max_ae = float(np.max(np.abs(deltas)))
            self.lbl_stats_summary.setText(
                f"{match_note} | Valid: {len(deltas)}/{len(meas_list)} | "
                f"Bias: {bias:+.4f} mm | MAE: {mae:.4f} mm | "
                f"SD: {sd:.4f} mm | MaxAE: {max_ae:.4f} mm"
            )
        else:
            bias = mae = sd = max_ae = 0.0
            self.lbl_stats_summary.setText(
                f"Valid: 0/{len(meas_list)} | No valid hole measurements"
            )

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
            self.lbl_stats_summary.setToolTip(
                f"{invalid_count} hole(s) were marked INVALID. "
                "No registration-size fallback was used."
            )

    # ─────────────────────────────────────────────────────────────────
    # Combinatorial Grid Search Experiment Runner
    # ─────────────────────────────────────────────────────────────────
    def run_grid_search_experiment(self):
        """Start the background grid search worker across all checked algorithms."""
        if self.latest_frame is None:
            QMessageBox.warning(self, "No Live Feed", "Camera feed is not running.")
            return

        if not self.current_registration:
            QMessageBox.warning(self, "No Plate", "Please load a Plate Registration JSON first.")
            return

        sel_bins = [name for name, chk in self.chk_bins.items() if chk.isChecked()]
        sel_subs = [name for name, chk in self.chk_subpixs.items() if chk.isChecked()]
        sel_mods = [name for name, chk in self.chk_models.items() if chk.isChecked()]

        if not sel_bins:
            QMessageBox.warning(self, "Checklist Incomplete", "Please select at least 1 Binarization method.")
            return
        if not sel_subs:
            QMessageBox.warning(self, "Checklist Incomplete", "Please select at least 1 Subpixel method.")
            return
        if not sel_mods:
            QMessageBox.warning(self, "Checklist Incomplete", "Please select at least 1 Super-Resolution model.")
            return

        prof = self._get_program_calibration()
        if prof is None:
            return

        self.btn_run_grid.setEnabled(False)
        self.btn_cancel_grid.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.table_grid_matrix.setRowCount(0)
        self.grid_runs_history.clear()

        # Grid worker crops in the same RAW pixel domain as Registration JSON.
        # It undistorts extracted contour points before applying the bound H.
        raw_frame = self.latest_frame.copy()

        self.grid_worker = GridSearchWorker(
            frame=raw_frame,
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
        self._refresh_calibration_profiles()
        self._refresh_history_filters()
        self._update_live_telemetry_bar()
        self.last_annotated_frame = None
