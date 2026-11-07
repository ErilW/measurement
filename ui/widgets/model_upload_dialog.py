"""
Model upload and management dialog for PyTorch SR weights.
Supports EDSR, SwinIR, HAN, NLSN, Real-ESRGAN.
"""

from pathlib import Path
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QFrame, QHeaderView
)
from core.sr_inference import SR_FAMILIES


class ModelUploadDialog(QDialog):
    model_updated = Signal()

    def __init__(self, sr_manager, parent=None):
        super().__init__(parent)
        self.sr = sr_manager
        self.setWindowTitle("Super-Resolution Models (x4 Weights)")
        self.resize(650, 480)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        # Header
        lbl_title = QLabel("UPLOAD & MANAGE PYTORCH .PT WEIGHTS")
        lbl_title.setStyleSheet("font-weight:800;font-size:11pt;color:#0F172A;")
        layout.addWidget(lbl_title)

        desc = QLabel(
            "Upload your trained PyTorch weights (.pt) for x4 Super-Resolution. "
            "RAW and Bicubic are built-in and do not require weights."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color:#64748B;font-size:9pt;")
        layout.addWidget(desc)

        # Registered models table
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Model Name", "Family", "Weights File (.pt)", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        # Upload Card
        upload_card = QFrame()
        upload_card.setStyleSheet("background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:10px;")
        up_layout = QVBoxLayout(upload_card)
        up_layout.setSpacing(8)

        lbl_up = QLabel("Upload New Weights File (.pt):")
        lbl_up.setStyleSheet("font-weight:700;color:#334155;")
        up_layout.addWidget(lbl_up)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Family:"))
        self.combo_family = QComboBox()
        self.combo_family.addItems(SR_FAMILIES)
        row1.addWidget(self.combo_family)

        row1.addWidget(QLabel("Model Identifier:"))
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("e.g. EDSR_x4_baseline")
        row1.addWidget(self.edit_name, 1)
        up_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.edit_path = QLineEdit()
        self.edit_path.setPlaceholderText("Select PyTorch .pt weights file...")
        self.edit_path.setReadOnly(True)
        row2.addWidget(self.edit_path, 1)

        btn_browse = QPushButton("Browse .pt...")
        btn_browse.setObjectName("secondary")
        btn_browse.clicked.connect(self._browse_file)
        row2.addWidget(btn_browse)

        btn_upload = QPushButton("Upload & Register")
        btn_upload.setObjectName("primary")
        btn_upload.clicked.connect(self._upload_model)
        row2.addWidget(btn_upload)
        up_layout.addLayout(row2)

        layout.addWidget(upload_card)

        # Bottom row
        bottom = QHBoxLayout()
        btn_delete = QPushButton("Remove Selected Model")
        btn_delete.setObjectName("secondary")
        btn_delete.clicked.connect(self._remove_selected)
        bottom.addWidget(btn_delete)
        bottom.addStretch(1)

        btn_close = QPushButton("Close")
        btn_close.setObjectName("secondary")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        layout.addLayout(bottom)

        self._refresh_table()

    def _refresh_table(self):
        models = self.sr.list_models()
        self.table.setRowCount(len(models))
        for r, m in enumerate(models):
            self.table.setItem(r, 0, QTableWidgetItem(m.name))
            self.table.setItem(r, 1, QTableWidgetItem(m.family))
            pt_name = Path(m.pt_path).name if m.pt_path else "Built-in"
            self.table.setItem(r, 2, QTableWidgetItem(pt_name))
            status_txt = "✓ Ready" if m.loaded else "❌ Weights Missing"
            self.table.setItem(r, 3, QTableWidgetItem(status_txt))

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select PyTorch .pt Weights", "", "PyTorch Weights (*.pt *.pth *.bin)"
        )
        if path:
            self.edit_path.setText(path)
            if not self.edit_name.text().strip():
                family = self.combo_family.currentText()
                stem = Path(path).stem
                self.edit_name.setText(stem if family in stem else f"{family}_{stem}")

    def _upload_model(self):
        src = self.edit_path.text().strip()
        name = self.edit_name.text().strip()
        family = self.combo_family.currentText()

        if not src or not Path(src).exists():
            QMessageBox.warning(self, "Invalid File", "Please select a valid .pt weights file.")
            return
        if not name:
            QMessageBox.warning(self, "Name Required", "Please enter a model name.")
            return

        try:
            info = self.sr.upload_model(name, family, src)
            QMessageBox.information(
                self, "Model Uploaded", f"✓ Successfully registered '{name}' ({family})!\nSaved to: {info.pt_path}"
            )
            self.edit_path.clear()
            self.edit_name.clear()
            self._refresh_table()
            self.model_updated.emit()
        except Exception as e:
            QMessageBox.critical(self, "Upload Failed", f"Error uploading model:\n{e}")

    def _remove_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        name = self.table.item(row, 0).text()
        if name in ("RAW", "Bicubic"):
            QMessageBox.warning(self, "Cannot Remove", "RAW and Bicubic are built-in models.")
            return

        reply = QMessageBox.question(
            self, "Remove Model", f"Remove model weights for '{name}'?", QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.sr.remove_model(name)
            self._refresh_table()
            self.model_updated.emit()

