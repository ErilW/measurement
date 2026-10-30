from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QSizePolicy,
    QStackedWidget, QVBoxLayout, QWidget
)

from ui.pages.live_page import LivePage
from ui.pages.register_page import RegisterPage
from ui.pages.calibration_page import CalibrationPage


class MainWindow(QMainWindow):
    """Application shell. Camera ownership stays in the shared controller."""

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("Hole Metrology")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.setStyleSheet(self._stylesheet())

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(22, 18, 22, 16)
        root_layout.setSpacing(16)

        header = QHBoxLayout()
        brand_col = QVBoxLayout()
        brand = QLabel("HOLE METROLOGY")
        brand.setObjectName("brand")
        subtitle = QLabel("Geometric registration and inspection")
        subtitle.setObjectName("muted")
        brand_col.addWidget(brand)
        brand_col.addWidget(subtitle)
        header.addLayout(brand_col)
        header.addStretch(1)

        self.status = QLabel("CAMERA DISCONNECTED")
        self.status.setObjectName("status")
        header.addWidget(self.status)
        root_layout.addLayout(header)

        nav = QHBoxLayout()
        nav.setSpacing(8)
        self.nav_buttons = {}
        for key, label in (("live", "Live Inspection"), ("register", "Register"), ("calibration", "Calibration")):
            button = QPushButton(label)
            button.setObjectName("nav")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, page=key: self.show_page(page))
            self.nav_buttons[key] = button
            nav.addWidget(button)
        nav.addStretch(1)
        root_layout.addLayout(nav)

        self.stack = QStackedWidget()
        self.live_page = LivePage(controller)
        self.register_page = RegisterPage(controller)
        self.calibration_page = CalibrationPage(controller)
        self.pages = {
            "live": self.live_page,
            "register": self.register_page,
            "calibration": self.calibration_page,
        }
        for page in self.pages.values():
            self.stack.addWidget(page)
        root_layout.addWidget(self.stack, 1)

        footer = QLabel("OpenCV • PySide6 • JSON registration")
        footer.setObjectName("muted")
        root_layout.addWidget(footer)
        self.setCentralWidget(root)

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._refresh_status)
        self.status_timer.start(500)
        self.show_page("live")

    def show_page(self, key: str):
        page = self.pages[key]
        self.stack.setCurrentWidget(page)
        for name, button in self.nav_buttons.items():
            button.setChecked(name == key)
        if hasattr(page, "on_activated"):
            page.on_activated()

    def _refresh_status(self):
        connected = self.controller.camera_connected
        self.status.setText("CAMERA CONNECTED" if connected else "CAMERA DISCONNECTED")
        self.status.setProperty("connected", connected)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    @staticmethod
    def _stylesheet():
        return """
        QMainWindow, QWidget { background: #f5f7fa; color: #182230; font-family: Segoe UI; font-size: 10pt; }
        QLabel#brand { font-size: 20pt; font-weight: 700; letter-spacing: 1px; color: #101828; }
        QLabel#muted { color: #667085; font-size: 9pt; }
        QLabel#status { background: #fee4e2; color: #b42318; border-radius: 12px; padding: 7px 12px; font-size: 8pt; font-weight: 700; }
        QLabel#status[connected="true"] { background: #dcfae6; color: #067647; }
        QPushButton#nav { background: transparent; border: 1px solid #d0d5dd; border-radius: 8px; padding: 10px 18px; font-weight: 600; color: #475467; }
        QPushButton#nav:hover { background: #eef2f6; }
        QPushButton#nav:checked { background: #175cd3; border-color: #175cd3; color: white; }
        QFrame#panel { background: white; border: 1px solid #e4e7ec; border-radius: 12px; }
        QLabel#section { font-size: 12pt; font-weight: 700; color: #101828; }
        QLabel#hint { color: #667085; }
        QPushButton { background: #175cd3; color: white; border: none; border-radius: 7px; padding: 9px 14px; font-weight: 600; }
        QPushButton:hover { background: #1849a9; }
        QPushButton:disabled { background: #cbd5e1; color: #64748b; }
        QLineEdit, QComboBox, QSpinBox { background: white; border: 1px solid #d0d5dd; border-radius: 6px; padding: 8px; }
        QTableWidget { background: white; border: 1px solid #e4e7ec; border-radius: 8px; gridline-color: #eaecf0; }
        QHeaderView::section { background: #f2f4f7; padding: 8px; border: none; font-weight: 600; }
        """
