from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QStackedWidget
from ui.pages.live_page import LivePage
from ui.pages.register_page import RegisterPage
from ui.pages.calibration_page import CalibrationPage

class MainWindow(QMainWindow):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("Hole Metrology")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self.setStyleSheet("""
        QMainWindow,QWidget {background:#f5f7fa;color:#182230;font-family:'Segoe UI';font-size:10pt}
        QLabel#brand {font-size:20pt;font-weight:700;color:#101828}
        QLabel#muted {color:#667085;font-size:9pt}
        QLabel#status {background:#fee4e2;color:#b42318;border-radius:12px;padding:7px 12px;font-size:8pt;font-weight:700}
        QLabel#status[connected="true"] {background:#dcfae6;color:#067647}
        QPushButton#nav {background:transparent;border:1px solid #d0d5dd;border-radius:8px;padding:10px 18px;font-weight:600;color:#475467}
        QPushButton#nav:checked {background:#175cd3;border-color:#175cd3;color:white}
        QFrame#panel {background:white;border:1px solid #e4e7ec;border-radius:12px}
        QLabel#section {font-size:12pt;font-weight:700;color:#101828}
        QPushButton {background:#175cd3;color:white;border:0;border-radius:7px;padding:9px 14px;font-weight:600}
        QPushButton:hover {background:#1849a9}
        QLineEdit,QSpinBox,QDoubleSpinBox {background:white;border:1px solid #d0d5dd;border-radius:6px;padding:8px}
        QTableWidget {background:white;border:1px solid #e4e7ec;border-radius:8px;gridline-color:#eaecf0}
        QHeaderView::section {background:#f2f4f7;padding:8px;border:0;font-weight:600}
        """)
        root = QWidget(); layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 16); layout.setSpacing(16)
        header = QHBoxLayout(); titles = QVBoxLayout()
        brand = QLabel("HOLE METROLOGY"); brand.setObjectName("brand")
        subtitle = QLabel("Geometric registration and inspection"); subtitle.setObjectName("muted")
        titles.addWidget(brand); titles.addWidget(subtitle); header.addLayout(titles); header.addStretch(1)
        self.status = QLabel("CAMERA DISCONNECTED"); self.status.setObjectName("status"); header.addWidget(self.status)
        layout.addLayout(header)
        nav = QHBoxLayout(); self.buttons = {}
        for key, label in (("live", "Live Inspection"), ("register", "Register"), ("calibration", "Calibration")):
            button = QPushButton(label); button.setObjectName("nav"); button.setCheckable(True)
            button.clicked.connect(lambda checked=False, k=key: self.show_page(k))
            self.buttons[key] = button; nav.addWidget(button)
        nav.addStretch(1); layout.addLayout(nav)
        self.stack = QStackedWidget()
        self.pages = {"live": LivePage(controller), "register": RegisterPage(controller), "calibration": CalibrationPage(controller)}
        for page in self.pages.values(): self.stack.addWidget(page)
        layout.addWidget(self.stack, 1)
        footer = QLabel("OpenCV • PySide6 • JSON registration"); footer.setObjectName("muted"); layout.addWidget(footer)
        self.setCentralWidget(root)
        self.timer = QTimer(self); self.timer.timeout.connect(self.refresh_status); self.timer.start(500)
        self.show_page("live")

    def show_page(self, key):
        self.stack.setCurrentWidget(self.pages[key])
        for name, button in self.buttons.items(): button.setChecked(name == key)
        self.pages[key].on_activated()

    def refresh_status(self):
        connected = self.controller.camera_connected
        self.status.setText("CAMERA CONNECTED" if connected else "CAMERA DISCONNECTED")
        self.status.setProperty("connected", connected)
        self.status.style().unpolish(self.status); self.status.style().polish(self.status)
