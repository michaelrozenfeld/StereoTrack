"""Dark, video-friendly Fusion theme with one accent colour."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#4cc9f0"
OK = "#52b788"
WARN = "#f4a261"
BAD = "#e63946"
INFO = "#8ecae6"
BG = "#1b1d23"
BG2 = "#23262e"
BG3 = "#2c3038"
FG = "#e6e8ec"
FG_DIM = "#9aa1ad"
BORDER = "#3a3f4a"

FLAG_COLORS = ["#2d6a4f", "#e9c46a", "#4cc9f0", "#e63946", "#f77f00", "#9d4edd", "#ff006e", "#6c757d", "#2b2d33"]
"""Strip colour per flag code (0 tracked … 8 not analysed)."""

STYLESHEET = f"""
QWidget {{ font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{ background: {BG3}; color: {FG}; border: 1px solid {BORDER}; padding: 4px; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 14px; padding: 8px 8px 6px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {FG_DIM}; }}
QPushButton {{ background: {BG3}; border: 1px solid {BORDER}; border-radius: 5px; padding: 5px 12px; color: {FG}; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {BG2}; }}
QPushButton:disabled {{ color: #666b75; border-color: #2f333b; }}
QPushButton[primary="true"] {{ background: {ACCENT}; color: #0b1520; border: none; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: #72d6f5; }}
QPushButton[primary="true"]:disabled {{ background: #2d4f5c; color: #6b7d86; }}
QPushButton[danger="true"] {{ background: #5c1f25; border-color: {BAD}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {BG2}; border: 1px solid {BORDER}; border-radius: 4px; padding: 3px 5px; color: {FG};
    selection-background-color: {ACCENT}; selection-color: #0b1520; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 4px; top: -1px; }}
QTabBar::tab {{ background: {BG2}; color: {FG_DIM}; padding: 6px 14px; border: 1px solid {BORDER};
    border-bottom: none; border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {BG3}; color: {FG}; }}
QProgressBar {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: 4px; text-align: center; color: {FG}; height: 18px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QScrollArea {{ border: none; }}
QTableWidget {{ background: {BG2}; gridline-color: {BORDER}; border: 1px solid {BORDER}; }}
QHeaderView::section {{ background: {BG3}; color: {FG_DIM}; border: none; border-right: 1px solid {BORDER}; padding: 4px; }}
QListWidget {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: 4px; }}
QListWidget::item {{ padding: 4px; }}
QListWidget::item:selected {{ background: #1f4a5a; color: {FG}; }}
QSlider::groove:horizontal {{ height: 6px; background: {BG3}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: #2d6f85; border-radius: 3px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 15px; height: 15px; }}
QLabel[dim="true"] {{ color: {FG_DIM}; }}
QLabel[h1="true"] {{ font-size: 17pt; font-weight: 600; }}
QLabel[h2="true"] {{ font-size: 12.5pt; font-weight: 600; }}
QFrame[card="true"] {{ background: {BG2}; border: 1px solid {BORDER}; border-radius: 8px; }}
QToolButton {{ background: transparent; border: none; color: {FG_DIM}; padding: 3px; }}
QToolButton:hover {{ color: {FG}; }}
QStatusBar {{ background: {BG2}; color: {FG_DIM}; }}
QMenuBar {{ background: {BG2}; }}
QMenuBar::item:selected {{ background: {BG3}; }}
QMenu {{ background: {BG2}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: #1f4a5a; }}
"""


def apply_theme(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    p.setColor(QPalette.Window, QColor(BG))
    p.setColor(QPalette.WindowText, QColor(FG))
    p.setColor(QPalette.Base, QColor(BG2))
    p.setColor(QPalette.AlternateBase, QColor(BG3))
    p.setColor(QPalette.ToolTipBase, QColor(BG3))
    p.setColor(QPalette.ToolTipText, QColor(FG))
    p.setColor(QPalette.Text, QColor(FG))
    p.setColor(QPalette.Button, QColor(BG3))
    p.setColor(QPalette.ButtonText, QColor(FG))
    p.setColor(QPalette.BrightText, QColor("#ffffff"))
    p.setColor(QPalette.Highlight, QColor(ACCENT))
    p.setColor(QPalette.HighlightedText, QColor("#0b1520"))
    p.setColor(QPalette.Link, QColor(ACCENT))
    p.setColor(QPalette.PlaceholderText, QColor(FG_DIM))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor("#666b75"))
    app.setPalette(p)
    app.setStyleSheet(STYLESHEET)
