"""GUI entry point."""
from __future__ import annotations

import logging
import os
import sys
import traceback


def run_gui(project_path: str | None = None) -> int:
    from PySide6.QtCore import Qt, QTimer, QUrl
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QApplication, QMessageBox

    from stereotrack import APP_NAME, ORG_NAME, __version__

    from . import diagnostics, theme
    from .icon import app_icon
    from .main_window import MainWindow

    previous_crash = diagnostics.setup(__version__)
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
        logging.getLogger("stereotrack").error("unhandled exception\n%s", text)
        try:
            win.error("Unexpected error", v, text)
        except Exception:  # noqa: BLE001
            QMessageBox.critical(None, "Unexpected error", text)

    sys.excepthook = excepthook
    app.aboutToQuit.connect(diagnostics.clean_exit)
    win.show()
    if previous_crash:
        def tell():
            box = QMessageBox(win)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("StereoTrack closed unexpectedly")
            box.setText("<b>StereoTrack closed unexpectedly last time.</b><br><br>Your project was autosaved (at most 20 s of "
                        "changes may be missing). Runs that were in progress are marked incomplete.<br><br>"
                        "If this keeps happening, please send the log file.")
            box.setDetailedText(previous_crash)
            open_btn = box.addButton("Open log folder", QMessageBox.ActionRole)
            box.addButton(QMessageBox.Ok)
            box.exec()
            if box.clickedButton() is open_btn:
                QDesktopServices.openUrl(QUrl.fromLocalFile(diagnostics.log_dir()))
        QTimer.singleShot(300, tell)
    if project_path and os.path.isfile(project_path):
        win.open_project(project_path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(run_gui(sys.argv[1] if len(sys.argv) > 1 else None))
