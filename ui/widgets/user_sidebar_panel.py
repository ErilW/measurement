"""Split sidebar panel for User Mode.

Top half: Registered Plates (card list with name, hole count, created date).
Bottom half: Calibration Profiles (card list with label, mm/px | px/mm, created date).
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Dict, Optional

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QFrame,
)


def _fmt_date(iso_str: str) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return iso_str[:16].replace("T", " ")


class _CardWidget(QFrame):
    """Simple explorer-style card item."""

    def __init__(self, title: str, line1: str, line2: str, selected: bool = False) -> None:
        super().__init__()
        self.setObjectName("sidebar_card")
        if selected:
            self.setStyleSheet(
                "QFrame#sidebar_card {"
                "  background: #EFF6FF; border: 1.5px solid #2563EB; border-radius: 8px;"
                "}"
            )
        else:
            self.setStyleSheet(
                "QFrame#sidebar_card {"
                "  background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px;"
                "}"
                "QFrame#sidebar_card:hover { background: #F8FAFC; border-color: #94A3B8; }"
            )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(2)

        lbl_title = QLabel(("✓ " if selected else "") + title)
        lbl_title.setStyleSheet(
            f"font-weight: 700; font-size: 9.5pt; color: {'#1D4ED8' if selected else '#0F172A'}; border: none; background: transparent;"
        )
        lbl_title.setWordWrap(False)
        lay.addWidget(lbl_title)

        lbl_1 = QLabel(line1)
        lbl_1.setStyleSheet("font-size: 8.5pt; color: #334155; border: none; background: transparent;")
        lay.addWidget(lbl_1)

        lbl_2 = QLabel(line2)
        lbl_2.setStyleSheet("font-size: 8pt; color: #64748B; border: none; background: transparent;")
        lay.addWidget(lbl_2)


class UserSidebarPanel(QWidget):
    """50/50 split sidebar for User Mode: Registered Plates (top) & Calibrations (bottom)."""

    plate_selected = Signal(str)        # registration.json path
    calibration_selected = Signal(str)  # profile_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # ── Top 50%: Plates ───────────────────────────────────────
        plate_box = QVBoxLayout()
        plate_box.setSpacing(4)
        lbl_plates = QLabel("PLATE TERDAFTAR")
        lbl_plates.setStyleSheet("font-weight: 700; font-size: 9pt; color: #334155;")
        plate_box.addWidget(lbl_plates)

        self.list_plates = QListWidget()
        self.list_plates.setSpacing(4)
        self.list_plates.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 4px; }"
            "QListWidget::item { background: transparent; border: none; padding: 0px; }"
        )
        self.list_plates.itemClicked.connect(self._on_plate_clicked)
        plate_box.addWidget(self.list_plates, 1)
        layout.addLayout(plate_box, 1)

        # ── Bottom 50%: Calibrations ──────────────────────────────
        calib_box = QVBoxLayout()
        calib_box.setSpacing(4)
        lbl_calibs = QLabel("KALIBRASI")
        lbl_calibs.setStyleSheet("font-weight: 700; font-size: 9pt; color: #334155;")
        calib_box.addWidget(lbl_calibs)

        self.list_calibs = QListWidget()
        self.list_calibs.setSpacing(4)
        self.list_calibs.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 4px; }"
            "QListWidget::item { background: transparent; border: none; padding: 0px; }"
        )
        self.list_calibs.itemClicked.connect(self._on_calib_clicked)
        calib_box.addWidget(self.list_calibs, 1)
        layout.addLayout(calib_box, 1)

    def refresh_plates(self, registrations: List[Dict], active_path: Optional[str] = None) -> None:
        self.list_plates.clear()
        for entry in registrations:
            path_str = str(entry["path"])
            is_sel = bool(active_path and str(active_path) == path_str)
            title = entry.get("plate_name", "PLATE")
            holes_n = entry.get("holes_count", 0)
            date_str = _fmt_date(entry.get("created_at", ""))
            card = _CardWidget(
                title=title,
                line1=f"{holes_n} lubang terdaftar",
                line2=f"Dibuat: {date_str}",
                selected=is_sel,
            )
            item = QListWidgetItem()
            item.setData(Qt.UserRole, path_str)
            item.setSizeHint(QSize(0, 68))
            self.list_plates.addItem(item)
            self.list_plates.setItemWidget(item, card)

    def refresh_calibrations(self, profiles: list, active_id: Optional[str] = None) -> None:
        self.list_calibs.clear()
        for prof in profiles:
            is_sel = bool(active_id and prof.profile_id == active_id)
            title = f"{prof.height_label} ({prof.resolution_w}×{prof.resolution_h})"
            mm_px = float(getattr(prof, "scale_mm_per_px", 0.0) or 0.0)
            if mm_px > 0:
                px_mm = 1.0 / mm_px
                scale_line = f"{mm_px:.4f} mm/px | {px_mm:.2f} px/mm"
            else:
                scale_line = "Belum ada skala"
            date_str = _fmt_date(getattr(prof, "created_at", ""))
            card = _CardWidget(
                title=title,
                line1=scale_line,
                line2=f"Dibuat: {date_str}",
                selected=is_sel,
            )
            item = QListWidgetItem()
            item.setData(Qt.UserRole, prof.profile_id)
            item.setSizeHint(QSize(0, 68))
            self.list_calibs.addItem(item)
            self.list_calibs.setItemWidget(item, card)

    def _on_plate_clicked(self, item: QListWidgetItem) -> None:
        path_str = item.data(Qt.UserRole)
        if path_str:
            self.plate_selected.emit(path_str)

    def _on_calib_clicked(self, item: QListWidgetItem) -> None:
        pid = item.data(Qt.UserRole)
        if pid:
            self.calibration_selected.emit(pid)
