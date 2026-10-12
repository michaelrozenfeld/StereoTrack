"""Drive a real tracking run and every analysis panel through the GUI code.

    python tests/gui_flow.py <project.stproj> <compare_cam1.txt> <compare_cam2.txt>
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication  # noqa: E402


def pump_until(cond, timeout):
    t = time.time()
    while not cond() and time.time() - t < timeout:
        QApplication.processEvents()
        time.sleep(0.05)
    return cond()


def main():
    proj, c1, c2 = sys.argv[1:4]
    from stereotrack.gui import theme
    from stereotrack.gui.main_window import MainWindow
    app = QApplication(sys.argv)
    theme.apply_theme(app)
    w = MainWindow()
    w.show()
    errors = []
    w.error = lambda title, exc, tb=None: errors.append(f"{title}: {exc}\n{tb or ''}")
    w.open_project(proj)
    n_runs = len(w.project.runs)
    w.show_page("track")
    tp = w.pages["track"]
    tp.videos.setChecked(False)
    tp.flagged.setChecked(True)
    t0 = time.time()
    tp.start()
    ok = pump_until(lambda: tp.task is None, 600)
    print(f"track: finished={ok} in {time.time() - t0:.0f}s, runs {n_runs} -> {len(w.project.runs)}, page={w._current.key}")
    w.show_page("analyze")
    ap = w.pages["analyze"]
    ap.panels[2].expected.setText("10")
    ap.panels[2].rests.setText("0-50, 1960-1997")
    ap.panels[4].f1.setText(c1)
    ap.panels[4].f2.setText(c2)
    ap.panels[4].sw.setText("1-30")
    ap.panels[4].ew.setText("1967-1996")
    for i, p in enumerate(ap.panels):
        ap.list.setCurrentRow(i)
        QApplication.processEvents()
        if not p.form_card.isEnabled():
            print(f"{p.short}: disabled (no stereo)")
            continue
        p.run()
        done = pump_until(lambda: p.task is None, 300)
        print(f"{p.short}: done={done} | {p.headline.text()[:150]}")
    for e in errors:
        print("ERROR", e)
    for pg in w.pages.values():
        if hasattr(pg, "shutdown"):
            pg.shutdown()
    w.project.dirty = False
    w.close()


main()
