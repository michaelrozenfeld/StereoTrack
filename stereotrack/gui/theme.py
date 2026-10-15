"""Dark, video-friendly theme: layered neutral surfaces, one accent colour,
slim controls. Colour tokens are module constants so widgets that paint
themselves use the same values as the style sheet."""
from __future__ import annotations

import os
import tempfile

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

# surfaces, darkest to lightest
BG = "#0f1115"          # window
BG2 = "#161920"         # cards, sidebar
BG3 = "#1d2129"         # inputs, hover
BG4 = "#262b35"         # pressed, selected
BORDER = "#262a33"
BORDER2 = "#333946"     # inputs, emphasised outlines
FG = "#e9ebef"
FG_DIM = "#949cab"
FG_FAINT = "#5b6271"

ACCENT = "#5aa2ff"      # lines, focus, links, selection
ACCENT_FILL = "#2f6fe4"  # primary buttons (white text passes contrast)
ACCENT_HOVER = "#3d7ff2"
ACCENT_SOFT = "#16263f"  # selected rows, active step
OK = "#3fbf87"
WARN = "#f2a94e"
BAD = "#f06464"
INFO = "#7cc0ff"
OK_SOFT, WARN_SOFT, BAD_SOFT, INFO_SOFT = "#11291f", "#2e2312", "#311719", "#132538"

RADIUS = 10

FLAG_COLORS = ["#2f8f68", "#e9c46a", "#4cc9f0", "#e63946", "#f77f00", "#9d4edd", "#ff006e", "#6c757d", "#252932"]
"""Strip colour per flag code (0 tracked … 8 not analysed)."""

SOFT = {"ok": (OK, OK_SOFT), "info": (INFO, INFO_SOFT), "warning": (WARN, WARN_SOFT), "warn": (WARN, WARN_SOFT),
        "problem": (BAD, BAD_SOFT), "bad": (BAD, BAD_SOFT)}

FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", "Arial"]


def _asset_dir() -> str:
    """The style sheet needs real files for check marks and arrows: write the
    tinted SVGs once per session to a temp folder."""
    from . import icons
    d = os.path.join(tempfile.gettempdir(), "stereotrack-theme")
    os.makedirs(d, exist_ok=True)
    for name, col, fn in (("check", "#ffffff", "check"), ("chev_down", FG_DIM, "down"), ("chev_down", FG_FAINT, "down_off"),
                          ("dot", "#ffffff", "dot")):
        data = icons.svg(name, col)
        if fn == "check":
            data = data.replace(b'stroke-width="1.8"', b'stroke-width="3"')
        path = os.path.join(d, fn + ".svg")
        try:
            if not os.path.isfile(path) or open(path, "rb").read() != data:
                with open(path, "wb") as f:
                    f.write(data)
        except OSError:
            pass
    up = os.path.join(d, "up.svg")
    try:
        with open(up, "wb") as f:
            f.write(icons.svg("chev_down", FG_DIM).replace(b'<path d="M6 9l6 6 6-6"/>', b'<path d="M6 15l6-6 6 6"/>'))
    except OSError:
        pass
    return d.replace("\\", "/")


def stylesheet(a: str) -> str:
    return f"""
* {{ outline: none; }}
QWidget {{ font-size: 10pt; color: {FG}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget#pageBody, QStackedWidget#pages {{ background: {BG}; }}
QToolTip {{ background: {BG4}; color: {FG}; border: 1px solid {BORDER2}; border-radius: 6px; padding: 6px 8px; }}

/* buttons */
QPushButton {{ background: {BG3}; border: 1px solid {BORDER2}; border-radius: 8px; padding: 6px 14px; color: {FG};
    min-height: 20px; }}
QPushButton:hover {{ background: {BG4}; border-color: #434a59; }}
QPushButton:pressed {{ background: {BG2}; }}
QPushButton:disabled {{ color: {FG_FAINT}; background: {BG2}; border-color: {BORDER}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:checked {{ background: {ACCENT_SOFT}; border-color: {ACCENT}; color: {FG}; }}
QPushButton[primary="true"] {{ background: {ACCENT_FILL}; color: #ffffff; border: 1px solid {ACCENT_FILL}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton[primary="true"]:pressed {{ background: #285fc2; }}
QPushButton[primary="true"]:disabled {{ background: #1b2c47; border-color: #1b2c47; color: #6f7f99; }}
QPushButton[danger="true"] {{ background: transparent; border-color: #5a2a2e; color: {BAD}; }}
QPushButton[danger="true"]:hover {{ background: {BAD_SOFT}; border-color: {BAD}; }}
QPushButton[danger="true"]:disabled {{ color: {FG_FAINT}; border-color: {BORDER}; }}
QPushButton[ghost="true"] {{ background: transparent; border-color: transparent; color: {FG_DIM}; }}
QPushButton[ghost="true"]:hover {{ background: {BG3}; color: {FG}; }}
QPushButton[big="true"] {{ padding: 9px 20px; font-size: 10.5pt; border-radius: 9px; }}
QPushButton::menu-indicator {{ image: url({a}/down.svg); width: 12px; subcontrol-position: right center; right: 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 7px; color: {FG_DIM}; padding: 4px; }}
QToolButton:hover {{ background: {BG3}; color: {FG}; }}
QToolButton:pressed {{ background: {BG4}; }}
QToolButton:checked {{ background: {ACCENT_SOFT}; color: {ACCENT}; border-color: #24426b; }}
QToolButton:disabled {{ color: {FG_FAINT}; }}
QToolButton[round="true"] {{ background: {ACCENT_FILL}; border-radius: 17px; border: none; }}
QToolButton[round="true"]:hover {{ background: {ACCENT_HOVER}; }}
QToolButton[round="true"]:disabled {{ background: #1b2c47; }}

/* inputs */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QAbstractSpinBox {{
    background: {BG3}; border: 1px solid {BORDER2}; border-radius: 7px; padding: 4px 8px; color: {FG};
    selection-background-color: {ACCENT_FILL}; selection-color: #ffffff; min-height: 20px; }}
QPlainTextEdit, QTextEdit {{ padding: 6px; }}
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: #434a59; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {FG_FAINT}; background: {BG2};
    border-color: {BORDER}; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 20px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; width: 18px; border: none; background: transparent; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-position: top right; margin: 2px 2px 0 0; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-position: bottom right; margin: 0 2px 2px 0; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::down-button:hover {{ background: {BG4}; border-radius: 4px; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({a}/up.svg); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({a}/down.svg); width: 10px; height: 10px; }}
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ border: none; width: 24px; subcontrol-position: right center; }}
QComboBox::down-arrow {{ image: url({a}/down.svg); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url({a}/down_off.svg); }}
QComboBox QAbstractItemView {{ background: {BG3}; border: 1px solid {BORDER2}; border-radius: 8px; padding: 4px;
    selection-background-color: {ACCENT_SOFT}; selection-color: {FG}; outline: none; }}
QComboBox QAbstractItemView::item {{ min-height: 26px; padding: 0 8px; border-radius: 5px; }}

QCheckBox, QRadioButton {{ spacing: 9px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 16px; height: 16px; border: 1px solid #4a5161;
    background: {BG3}; }}
QCheckBox::indicator {{ border-radius: 5px; }}
QRadioButton::indicator {{ border-radius: 9px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT_FILL}; border-color: {ACCENT_FILL}; image: url({a}/check.svg); }}
QRadioButton::indicator:checked {{ background: {ACCENT_FILL}; border-color: {ACCENT_FILL}; image: url({a}/dot.svg); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {BORDER2}; background: {BG2}; }}
QCheckBox::indicator:checked:disabled {{ background: #1b2c47; border-color: #1b2c47; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {FG_FAINT}; }}

/* containers */
QGroupBox {{ border: 1px solid {BORDER}; border-radius: {RADIUS}px; margin-top: 16px; padding: 10px 10px 8px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {FG_DIM}; }}
QFrame[card="true"] {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: {RADIUS + 2}px; }}
QFrame[card="true"] QLabel, QFrame[card="true"] QCheckBox, QFrame[card="true"] QRadioButton {{ background: transparent; }}
QFrame[tile="true"] {{ background: {BG3}; border: 1px solid {BORDER}; border-radius: {RADIUS}px; }}
QFrame[tile="true"] QLabel {{ background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {BORDER2}; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {BORDER}; top: -1px; }}
QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
QTabBar::tab {{ background: transparent; color: {FG_DIM}; padding: 7px 14px 8px 14px; border: none;
    border-bottom: 2px solid transparent; margin-right: 4px; }}
QTabBar::tab:hover {{ color: {FG}; }}
QTabBar::tab:selected {{ color: {FG}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}
QTabBar::tab:disabled {{ color: {FG_FAINT}; }}

QProgressBar {{ background: {BG4}; border: none; border-radius: 4px; max-height: 8px; min-height: 8px; color: transparent;
    text-align: center; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACCENT_FILL}, stop:1 {ACCENT});
    border-radius: 4px; }}

QTableWidget, QTableView, QTreeView {{ background: {BG2}; alternate-background-color: {BG3}; gridline-color: {BORDER};
    border: 1px solid {BORDER}; border-radius: 8px; selection-background-color: {ACCENT_SOFT}; selection-color: {FG}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {BG3}; color: {FG_DIM}; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {BG3}; border: none; }}
QListWidget, QListView {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px; }}
QListWidget::item, QListView::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:hover {{ background: {BG3}; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {FG}; }}

QSlider {{ background: transparent; min-height: 18px; }}
QSlider::groove:horizontal {{ height: 4px; background: {BG4}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #ffffff; border: 3px solid {ACCENT_FILL}; width: 8px; height: 8px;
    margin: -6px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ border-color: {ACCENT}; }}
QSlider::sub-page:horizontal:disabled {{ background: {FG_FAINT}; }}
QSlider::handle:horizontal:disabled {{ border-color: {FG_FAINT}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #343a46; border-radius: 3px; min-height: 30px; margin: 0 1px; }}
QScrollBar::handle:horizontal {{ background: #343a46; border-radius: 3px; min-width: 30px; margin: 1px 0; }}
QScrollBar::handle:hover {{ background: #4a5262; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* text roles */
QLabel {{ background: transparent; }}
QLabel[dim="true"] {{ color: {FG_DIM}; }}
QLabel[h1="true"] {{ font-size: 19pt; font-weight: 600; }}
QLabel[h2="true"] {{ font-size: 11.5pt; font-weight: 600; }}
QLabel[eyebrow="true"] {{ color: {ACCENT}; font-size: 8pt; font-weight: 700; letter-spacing: 1.5px; }}
QLabel[caption="true"] {{ color: {FG_FAINT}; font-size: 8pt; font-weight: 700; letter-spacing: 1.2px; }}
QLabel[mono="true"] {{ font-family: "Cascadia Mono", Consolas, monospace; }}

/* chrome */
QStatusBar {{ background: {BG}; color: {FG_DIM}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: none; }}
QMenuBar {{ background: {BG}; padding: 2px 4px; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item {{ background: transparent; padding: 5px 10px; border-radius: 6px; color: {FG_DIM}; }}
QMenuBar::item:selected {{ background: {BG3}; color: {FG}; }}
QMenu {{ background: {BG3}; border: 1px solid {BORDER2}; border-radius: 10px; padding: 5px; }}
QMenu::item {{ padding: 6px 28px 6px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {ACCENT_SOFT}; }}
QMenu::item:disabled {{ color: {FG_FAINT}; }}
QMenu::separator {{ height: 1px; background: {BORDER2}; margin: 5px 6px; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 6px; }}
QMenu::indicator:checked {{ image: url({a}/check.svg); background: {ACCENT_FILL}; border-radius: 4px; }}
QDialogButtonBox QPushButton {{ min-width: 76px; }}
QMessageBox QLabel {{ color: {FG}; }}
"""


def apply_theme(app: QApplication):
    app.setStyle("Fusion")
    f = QFont()
    f.setFamilies(FONT_FAMILIES)
    f.setPointSizeF(10)
    f.setHintingPreference(QFont.PreferNoHinting)
    app.setFont(f)
    p = QPalette()
    p.setColor(QPalette.Window, QColor(BG))
    p.setColor(QPalette.WindowText, QColor(FG))
    p.setColor(QPalette.Base, QColor(BG3))
    p.setColor(QPalette.AlternateBase, QColor(BG2))
    p.setColor(QPalette.ToolTipBase, QColor(BG4))
    p.setColor(QPalette.ToolTipText, QColor(FG))
    p.setColor(QPalette.Text, QColor(FG))
    p.setColor(QPalette.Button, QColor(BG3))
    p.setColor(QPalette.ButtonText, QColor(FG))
    p.setColor(QPalette.BrightText, QColor("#ffffff"))
    p.setColor(QPalette.Highlight, QColor(ACCENT_FILL))
    p.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    p.setColor(QPalette.Link, QColor(ACCENT))
    p.setColor(QPalette.PlaceholderText, QColor(FG_FAINT))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(FG_FAINT))
    app.setPalette(p)
    app.setStyleSheet(stylesheet(_asset_dir()))
