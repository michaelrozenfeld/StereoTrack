"""GUI entry point."""
from __future__ import annotations

import logging
import os
import sys
import traceback


def _log_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "StereoTrack", "logs")
    os.makedirs(d, exist_ok=True)
    return d


def run_gui(project_path: str | None = None) -> int:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from stereotrack import APP_NAME, ORG_NAME

    from . import theme
    from .icon import app_icon
    from .main_window import MainWindow

    logging.basicConfig(filename=os.path.join(_log_dir(), "stereotrack.log"), level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("LE-RRO.StereoTrack")
        except Exception:  # noqa: BLE001
            pass
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setWindowIcon(app_icon())
    theme.apply_theme(app)
    win = MainWindow()

    def excepthook(t, v, tb):
        text = "".join(traceback.format_exception(t, v, tb))
        logging.error(text)
        try:
            win.error("Unexpected error", v, text)
        except Exception:  # noqa: BLE001
            QMessageBox.critical(None, "Unexpected error", text)

    sys.excepthook = excepthook
    win.show()
    if project_path and os.path.isfile(project_path):
        win.open_project(project_path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(run_gui(sys.argv[1] if len(sys.argv) > 1 else None))
