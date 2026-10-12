"""Reliability: background-thread lifetime, crash capture, and a GUI stress
test. Crash-prone checks run in a child process so a regression shows as a
failed test instead of killing the test run."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from conftest import needs_lab

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _child(code: str, env_extra: dict | None = None, timeout=180):
    env = dict(os.environ, PYTHONPATH=ROOT, QT_QPA_PLATFORM="offscreen", **(env_extra or {}))
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def test_dropping_a_finished_task_never_aborts():
    """Regression for the crash in the field (Qt6Core.dll, 0xC0000409): a page
    dropped its last reference to a Task in the 'succeeded' slot, before the
    thread had really ended, and Qt aborted the process."""
    rc, out, err = _child("""
        import gc, sys
        from PySide6.QtCore import QCoreApplication, QTimer
        from stereotrack.gui.workers import Task
        app = QCoreApplication(sys.argv)
        h = {"t": None, "n": 0}
        def start():
            t = Task(lambda progress, cancel: sum(range(20000)))
            h["t"] = t
            def done(_):
                h["t"] = None
                gc.collect()
                h["n"] += 1
                if h["n"] >= 1000:
                    print("ok"); app.quit()
                else:
                    QTimer.singleShot(0, start)
            t.succeeded.connect(done)
            t.start()
        QTimer.singleShot(0, start)
        app.exec()
    """)
    assert rc == 0 and "ok" in out, f"exit code {rc:#x}: {err[-500:]}"


def test_stop_all_tasks_cancels_and_waits():
    rc, out, err = _child("""
        import sys, time
        from PySide6.QtCore import QCoreApplication
        from stereotrack.gui.workers import Task, running_tasks, stop_all_tasks
        app = QCoreApplication(sys.argv)
        def slow(progress, cancel):
            while not cancel.is_set():
                time.sleep(0.01)
        ts = [Task(slow, name=f"t{i}") for i in range(3)]
        for t in ts: t.start()
        time.sleep(0.2)
        assert len(running_tasks()) == 3
        assert stop_all_tasks(5000)
        assert not running_tasks()
        del ts
        print("ok")
    """)
    assert rc == 0 and "ok" in out, err[-500:]


def test_native_crash_is_captured_and_reported_next_start(tmp_path):
    env = {"LOCALAPPDATA": str(tmp_path)}
    rc, _, _ = _child("""
        import faulthandler
        from stereotrack.gui import diagnostics
        assert diagnostics.setup("test") is None
        faulthandler._sigsegv()          # simulate a native crash
    """, env)
    assert rc != 0
    crash = (tmp_path / "StereoTrack" / "logs" / "crash.log").read_text(encoding="utf-8")
    assert "Fatal Python error" in crash and "Current thread" in crash
    rc, out, err = _child("""
        from stereotrack.gui import diagnostics
        prev = diagnostics.setup("test")
        print("PREV:" + repr(prev))
        diagnostics.clean_exit()
        print("AGAIN:" + repr(diagnostics.setup("test")))
        diagnostics.clean_exit()
    """, env)
    assert rc == 0, err
    assert "PREV:None" not in out and "Fatal Python error" in out      # reported on the next start
    assert "AGAIN:None" in out                                          # a clean exit is not reported


@needs_lab
def test_gui_stress_runs_cancel_analyses_playback(qtbot, linear_run, monkeypatch):
    """Several real runs back to back (one cancelled), with analyses, playback
    and page switching in between; memory must not keep growing."""
    import psutil
    from PySide6.QtWidgets import QApplication, QMessageBox
    from stereotrack.gui import theme
    from stereotrack.gui.main_window import MainWindow
    from stereotrack.gui.workers import running_tasks
    p, _ = linear_run
    theme.apply_theme(QApplication.instance())
    w = MainWindow()
    qtbot.addWidget(w)
    errors = []
    w.error = lambda title, exc, tb=None: errors.append(f"{title}: {exc}")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))   # delete incomplete runs
    w.show()
    w.open_project(p.path)
    proc = psutil.Process()
    rss = []
    tp = w.pages["track"]
    for i in range(5):
        w.show_page("track")
        for cb in (tp.videos, tp.flagged, tp.figs):
            cb.setChecked(False)
        tp.start()
        if i == 2:                                        # cancel one run part-way
            qtbot.wait(1500)
            tp.cancel()
        qtbot.waitUntil(lambda: tp.task is None, timeout=180000)
        w.show_page("results")
        tl = w.pages["results"].timeline
        tl.set_frame(0)
        tl.speed.setCurrentIndex(6)
        tl.toggle_play()
        qtbot.wait(800)
        tl.pause()
        w.show_page("tune")
        qtbot.wait(300)
        w.show_page("analyze")
        panel = w.pages["analyze"].panels[3]              # noise spectrum
        w.pages["analyze"].list.setCurrentRow(3)
        panel.run()
        qtbot.waitUntil(lambda: panel.task is None, timeout=60000)
        QApplication.processEvents()
        rss.append(proc.memory_info().rss / 1e6)
    qtbot.waitUntil(lambda: not running_tasks(), timeout=10000)
    for pg in w.pages.values():
        if hasattr(pg, "shutdown"):
            pg.shutdown()
    w.project.dirty = False
    assert not errors, errors
    assert rss[-1] - rss[1] < 300, f"memory grew from {rss[1]:.0f} to {rss[-1]:.0f} MB over runs: {rss}"
