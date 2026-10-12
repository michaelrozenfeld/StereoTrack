"""Drive the GUI offscreen and save a screenshot of every page.

    python tests/gui_smoke.py <project.stproj> <out_dir> [pages...]
"""
from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402


def pump(sec):
    t = time.time()
    while time.time() - t < sec:
        QApplication.processEvents()
        time.sleep(0.02)


def main():
    proj, out = sys.argv[1], sys.argv[2]
    pages = sys.argv[3:] or ["videos", "calibration", "points", "tune", "track", "results", "analyze"]
    os.makedirs(out, exist_ok=True)
    from stereotrack.gui import theme
    from stereotrack.gui.main_window import MainWindow
    app = QApplication.instance() or QApplication(sys.argv)
    theme.apply_theme(app)
    w = MainWindow()
    w.resize(1600, 980)
    w.show()
    pump(0.5)
    w.grab().save(os.path.join(out, "00_start.png"))
    w.open_project(proj)
    pump(1.0)
    for i, key in enumerate(pages, 1):
        w.show_page(key)
        pump(1.0)
        if key == "tune":
            pg = w.pages["tune"]
            pg.timeline.set_frame(300)
            pump(8.0)
        if key == "results":
            pg = w.pages["results"]
            for t in range(pg.tabs.count()):
                pg.tabs.setCurrentIndex(t)
                pump(1.0)
                w.grab().save(os.path.join(out, f"{i:02d}_{key}_tab{t}.png"))
            pg.tabs.setCurrentIndex(0)
        w.grab().save(os.path.join(out, f"{i:02d}_{key}.png"))
    for p in w.pages.values():
        if hasattr(p, "shutdown"):
            p.shutdown()
    w.project.dirty = False
    w.close()
    print("screenshots in", out)


if __name__ == "__main__":
    main()
