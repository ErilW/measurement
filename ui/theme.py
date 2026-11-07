"""
Centralized theme and stylesheet for the Hole Metrology application.
Light panels, dark viewports, one primary blue action per page, clear hierarchy.
"""

# ── Colour palette ──────────────────────────────────────────────
BG_APP       = "#F0F2F5"
BG_PANEL     = "#FFFFFF"
BG_VIEWPORT  = "#0C111D"
BG_HEADER    = "#FFFFFF"
BG_INPUT     = "#FFFFFF"
BG_HOVER     = "#F1F5F9"
BG_TABLE_ALT = "#F8FAFC"
BG_TABLE_HDR = "#F1F5F9"

TEXT_PRIMARY   = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED     = "#94A3B8"
TEXT_WHITE     = "#FFFFFF"

BORDER        = "#E2E8F0"
BORDER_INPUT  = "#CBD5E1"

BLUE_PRIMARY  = "#1D4ED8"
BLUE_HOVER    = "#1E40AF"
BLUE_LIGHT    = "#EFF6FF"

GREEN_BG      = "#DCFCE7"
GREEN_TEXT    = "#166534"

RED_PRIMARY   = "#EF4444"
RED_HOVER     = "#DC2626"
RED_BG        = "#FEE2E2"
RED_TEXT      = "#991B1B"

YELLOW_BG     = "#FEF3C7"
YELLOW_TEXT   = "#92400E"

CYAN_ACCENT   = "#00E5FF"


# ── Master stylesheet applied to MainWindow ─────────────────────
APP_STYLESHEET = f"""
QMainWindow, QWidget {{
    background: {BG_APP};
    color: {TEXT_PRIMARY};
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 10pt;
}}

/* ── Panels ───────────────────────────────────────────────── */
QFrame#panel {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}

/* ── Section titles ───────────────────────────────────────── */
QLabel#section {{
    font-size: 11pt;
    font-weight: 700;
    color: {TEXT_PRIMARY};
}}
QLabel#muted {{
    color: {TEXT_MUTED};
    font-size: 9pt;
}}

/* ── Primary button ───────────────────────────────────────── */
QPushButton#primary {{
    background: {BLUE_PRIMARY};
    color: {TEXT_WHITE};
    border: none;
    border-radius: 7px;
    padding: 9px 18px;
    font-weight: 700;
    font-size: 10pt;
}}
QPushButton#primary:hover {{
    background: {BLUE_HOVER};
}}
QPushButton#primary:disabled {{
    background: {BORDER};
    color: {TEXT_MUTED};
}}

/* ── Secondary button ─────────────────────────────────────── */
QPushButton#secondary {{
    background: {BG_HOVER};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER_INPUT};
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 600;
}}
QPushButton#secondary:hover {{
    background: {BORDER};
}}

/* ── Danger button ────────────────────────────────────────── */
QPushButton#danger {{
    background: {RED_PRIMARY};
    color: {TEXT_WHITE};
    border: none;
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 600;
}}
QPushButton#danger:hover {{
    background: {RED_HOVER};
}}

/* ── Navigation tabs ──────────────────────────────────────── */
QPushButton#nav {{
    background: transparent;
    border: 1px solid {BORDER_INPUT};
    border-radius: 8px;
    padding: 9px 20px;
    font-weight: 600;
    color: {TEXT_SECONDARY};
}}
QPushButton#nav:hover {{
    background: {BG_HOVER};
}}
QPushButton#nav:checked {{
    background: {BLUE_PRIMARY};
    border-color: {BLUE_PRIMARY};
    color: {TEXT_WHITE};
}}

/* ── Inputs ───────────────────────────────────────────────── */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG_INPUT};
    border: 1px solid {BORDER_INPUT};
    border-radius: 6px;
    padding: 7px 10px;
    color: {TEXT_PRIMARY};
    selection-background-color: {BLUE_PRIMARY};
}}
QComboBox::drop-down {{
    border: none;
    padding-right: 8px;
}}

/* ── Tables ───────────────────────────────────────────────── */
QTableWidget {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    gridline-color: {BG_HOVER};
    font-size: 9pt;
}}
QTableWidget::item {{
    padding: 4px 8px;
}}
QTableWidget::item:selected {{
    background: {BLUE_LIGHT};
    color: {TEXT_PRIMARY};
}}
QHeaderView::section {{
    background: {BG_TABLE_HDR};
    padding: 8px 6px;
    border: none;
    font-weight: 700;
    font-size: 9pt;
    color: {TEXT_SECONDARY};
}}

/* ── Tab widget ───────────────────────────────────────────── */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background: {BG_PANEL};
}}
QTabBar::tab {{
    background: {BG_HOVER};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
    color: {TEXT_SECONDARY};
}}
QTabBar::tab:selected {{
    background: {BG_PANEL};
    color: {BLUE_PRIMARY};
    font-weight: 700;
}}

/* ── Sliders ──────────────────────────────────────────────── */
QSlider::groove:horizontal {{
    height: 6px;
    background: {BORDER};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {BLUE_PRIMARY};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {BLUE_PRIMARY};
    border: 2px solid {BG_PANEL};
    width: 16px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 8px;
}}

/* ── Scrollbar ────────────────────────────────────────────── */
QScrollBar:vertical {{
    background: {BG_APP};
    width: 8px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_INPUT};
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

/* ── Status badge ─────────────────────────────────────────── */
QLabel#badge_live {{
    background: {GREEN_BG};
    color: {GREEN_TEXT};
    border-radius: 12px;
    padding: 5px 14px;
    font-size: 9pt;
    font-weight: 700;
}}
QLabel#badge_off {{
    background: {RED_BG};
    color: {RED_TEXT};
    border-radius: 12px;
    padding: 5px 14px;
    font-size: 9pt;
    font-weight: 700;
}}

/* ── Group box ────────────────────────────────────────────── */
QGroupBox {{
    font-weight: 700;
    font-size: 9pt;
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 14px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}}

/* ── Dialog ───────────────────────────────────────────────── */
QDialog {{
    background: {BG_PANEL};
}}
"""

