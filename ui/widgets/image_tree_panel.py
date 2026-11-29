"""Shared folder image tree panel.

Used by Calibration, Register Plate, and Live Inspection so every
page can work from picked photos, not only from the camera: load a
folder, click an image in the tree, and the page shows that image in
its centre view.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff",
              ".dng", ".cr2", ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2")


class ImageTreePanel(QWidget):
    """Folder tree of images; emits the picked file path."""

    image_picked = Signal(str)
    camera_mode_requested = Signal()
    folder_loaded = Signal(str)

    def __init__(self, parent: QWidget | None = None, show_camera_button: bool = True) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        lbl = QLabel("FOLDER GAMBAR")
        lbl.setStyleSheet("font-weight:700;font-size:9pt;color:#334155;")
        layout.addWidget(lbl)

        self.btn_folder = QPushButton("📁 Muat Folder…")
        self.btn_folder.setObjectName("secondary")
        self.btn_folder.clicked.connect(self._load_folder)
        layout.addWidget(self.btn_folder)

        self.btn_camera = QPushButton("📷 Mode Kamera")
        self.btn_camera.setObjectName("secondary")
        self.btn_camera.clicked.connect(self.camera_mode_requested.emit)
        self.btn_camera.setVisible(show_camera_button)
        layout.addWidget(self.btn_camera)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.tree, 1)

        self.lbl_status = QLabel("Sumber: kamera")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setObjectName("muted")
        layout.addWidget(self.lbl_status)

        self.folder_path: str | None = None

    def _load_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Pilih Folder Gambar")
        if not folder:
            return
        self.load_folder(folder)

    def load_folder(self, folder: str) -> None:
        if not folder or not os.path.isdir(folder):
            return
        self.folder_path = folder
        self.tree.clear()
        root_item = QTreeWidgetItem(self.tree, [os.path.basename(folder) or folder])
        root_item.setExpanded(True)
        count = 0
        for dirpath, _dirnames, filenames in os.walk(folder):
            rel = os.path.relpath(dirpath, folder)
            parent = root_item
            if rel != ".":
                parent = QTreeWidgetItem(root_item, [rel])
            for name in sorted(filenames):
                if name.lower().endswith(IMAGE_EXTS):
                    item = QTreeWidgetItem(parent, [name])
                    item.setData(0, Qt.UserRole, os.path.join(dirpath, name))
                    count += 1
        self.tree.expandAll()
        self.lbl_status.setText(f"{count} gambar di folder. Klik satu gambar untuk menampilkannya.")
        self.folder_loaded.emit(folder)

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        path = item.data(0, Qt.UserRole)
        if path:
            self.image_picked.emit(path)

    def set_status(self, text: str) -> None:
        self.lbl_status.setText(text)
