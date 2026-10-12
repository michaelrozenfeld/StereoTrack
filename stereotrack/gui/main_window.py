"""Main window: step rail on the left, one page per step, project handling."""
from __future__ import annotations

import os
import traceback

from PySide6.QtCore import QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout,
                               QWidget)

from stereotrack import APP_NAME, ORG_NAME, __version__
from stereotrack.core.project import PROJECT_EXT, Project

from . import theme
from .widgets import button, label

STEPS = [
    ("videos", "Videos", "Load one or two synchronized videos"),
    ("calibration", "Calibration", "Stereo calibration (two cameras) or 2D scale (one camera)"),
    ("points", "Points", "Click the points to track"),
    ("tune", "Preview & tune", "Check the tracking on the hardest frames"),
    ("track", "Track", "Run the full tracking"),
    ("results", "Results", "Review quality, export"),
    ("analyze", "Analyze", "3D, rigid body, known motion, noise, comparison"),
]


class Page(QWidget):
    """Base page. ctx is the MainWindow."""

    key = ""

    def __init__(self, ctx: "MainWindow"):
        super().__init__()
        self.ctx = ctx

    @property
    def project(self) -> Project:
        return self.ctx.project

    def on_enter(self):
        """Called whenever the page becomes visible."""

    def on_leave(self):
        """Called when another page is shown."""

    def status(self) -> tuple[str, str]:
        """('done' | 'todo' | 'warn' | 'locked', tooltip)."""
        return "todo", ""


class StepButton(QPushButton):
    def __init__(self, n, title, sub):
        super().__init__()
        self.n, self.title, self.sub = n, title, sub
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(54)
        self.set_state("todo")

    def set_state(self, state, tip=""):
        icon = {"done": "✓", "warn": "!", "todo": str(self.n), "locked": str(self.n)}[state]
        col = {"done": theme.OK, "warn": theme.WARN, "todo": theme.FG_DIM, "locked": "#555a64"}[state]
        self.setText(f"  {icon}   {self.title.replace('&', '&&')}")
        self.setToolTip((self.sub + ("\n" + tip if tip else "")).strip())
        self.setEnabled(state != "locked")
        self.setStyleSheet(f"""
            QPushButton {{ text-align: left; padding-left: 10px; border: none; border-left: 3px solid transparent;
                          border-radius: 0; background: transparent; color: {theme.FG if state != 'locked' else '#555a64'};
                          font-size: 11pt; }}
            QPushButton:hover {{ background: {theme.BG3}; }}
            QPushButton:checked {{ background: {theme.BG3}; border-left: 3px solid {theme.ACCENT}; font-weight: 600; }}
            QPushButton::menu-indicator {{ width: 0; }}
        """)
        self._col = col


class NewProjectDialog(QDialog):
    def __init__(self, parent=None, folder=""):
        super().__init__(parent)
        self.setWindowTitle("New project")
        self.setMinimumWidth(520)
        lay = QVBoxLayout(self)
        lay.addWidget(label("A project keeps the videos, calibration, points, settings and every run together. "
                            "A folder with the project's name is created in the location you choose.", dim=True))
        form = QFormLayout()
        self.name = QLineEdit("My tracking project")
        self.folder = QLineEdit(folder or os.path.join(os.path.expanduser("~"), "Documents", "StereoTrack"))
        browse = button("Browse…", slot=self._browse)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addRow("Name", self.name)
        form.addRow("Location", row)
        lay.addLayout(form)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Project location", self.folder.text())
        if d:
            self.folder.setText(d)

    def path(self) -> str:
        name = "".join(ch for ch in self.name.text().strip() if ch not in '<>:"/\\|?*') or "Project"
        return os.path.join(self.folder.text().strip(), name, name + PROJECT_EXT)


class MainWindow(QMainWindow):
    project_changed = Signal()
    results_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 920)
        self.settings = QSettings(ORG_NAME, APP_NAME)
        self.project: Project | None = None
        self.results = None
        self.pages: dict[str, Page] = {}
        self._build()
        self._autosave = QTimer(self)
        self._autosave.timeout.connect(self.autosave)
        self._autosave.start(20000)

    # -- layout ---------------------------------------------------------------------------
    def _build(self):
        from .pages.analyze import AnalyzePage
        from .pages.calibration import CalibrationPage
        from .pages.points import PointsPage
        from .pages.results import ResultsPage
        from .pages.start import StartPage
        from .pages.track import TrackPage
        from .pages.tune import TunePage
        from .pages.videos import VideosPage
        central = QWidget()
        h = QHBoxLayout(central)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.rail = QWidget()
        self.rail.setFixedWidth(210)
        self.rail.setStyleSheet(f"background: {theme.BG2};")
        rl = QVBoxLayout(self.rail)
        rl.setContentsMargins(0, 14, 0, 10)
        rl.setSpacing(2)
        self.proj_label = label("", h2=True)
        self.proj_label.setContentsMargins(14, 0, 8, 10)
        rl.addWidget(self.proj_label)
        self.step_buttons: dict[str, StepButton] = {}
        for i, (key, title, sub) in enumerate(STEPS):
            b = StepButton(i + 1, title, sub)
            b.clicked.connect(lambda _=False, k=key: self.show_page(k))
            rl.addWidget(b)
            self.step_buttons[key] = b
        rl.addStretch(1)
        ver = label(f"{APP_NAME} {__version__}", dim=True)
        ver.setContentsMargins(14, 0, 0, 0)
        rl.addWidget(ver)
        h.addWidget(self.rail)
        self.stack = QStackedWidget()
        h.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.start = StartPage(self)
        self.stack.addWidget(self.start)
        for cls in (VideosPage, CalibrationPage, PointsPage, TunePage, TrackPage, ResultsPage, AnalyzePage):
            p = cls(self)
            self.pages[p.key] = p
            self.stack.addWidget(p)
        self._menus()
        self.statusBar().showMessage("Ready")
        self._current = None
        self.show_start()

    def _menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._act(m, "&New project…", self.new_project, QKeySequence.New)
        self._act(m, "&Open project…", self.open_project_dialog, QKeySequence.Open)
        self.recent_menu = m.addMenu("Open &recent")
        m.aboutToShow.connect(self._fill_recent)
        self._act(m, "&Save", self.save_project, QKeySequence.Save)
        self._act(m, "Save &as…", self.save_project_as, QKeySequence.SaveAs)
        m.addSeparator()
        self._act(m, "Import MATLAB TMConfig / TMResults…", self.import_matlab)
        self._act(m, "Open a run folder…", self.open_run_folder)
        m.addSeparator()
        self._act(m, "Show project folder", self.show_project_folder)
        self._act(m, "E&xit", self.close, QKeySequence.Quit)
        t = mb.addMenu("&Tools")
        self._act(t, "Stereo calibration wizard…", self.calibration_wizard)
        self._act(t, "Convert a MATLAB calibration to JSON…", self.convert_calibration)
        self.gpu_act = self._act(t, "Use the GPU for video views", self.toggle_gpu)
        self.gpu_act.setCheckable(True)
        from .widgets import gpu_video_enabled
        self.gpu_act.setChecked(gpu_video_enabled())
        hm = mb.addMenu("&Help")
        self._act(hm, "User guide", self.open_guide, QKeySequence.HelpContents)
        self._act(hm, "Keyboard shortcuts", self.show_shortcuts)
        self._act(hm, "Open log folder", self.open_log_folder)
        self._act(hm, f"About {APP_NAME}", self.about)

    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(slot)
        menu.addAction(a)
        return a

    # -- navigation -----------------------------------------------------------------------
    def show_start(self):
        if self._current:
            self._current.on_leave()
        self._current = None
        self.stack.setCurrentWidget(self.start)
        for b in self.step_buttons.values():
            b.setChecked(False)
            b.set_state("locked")
        self.proj_label.setText(APP_NAME)
        self.start.on_enter()

    def show_page(self, key: str):
        if self.project is None:
            return
        page = self.pages[key]
        if self._current is page:
            self.step_buttons[key].setChecked(True)
            return
        if self._current:
            self._current.on_leave()
        self._current = page
        self.stack.setCurrentWidget(page)
        for k, b in self.step_buttons.items():
            b.setChecked(k == key)
        try:
            page.on_enter()
        except Exception as e:  # noqa: BLE001
            self.error("Could not open this step", e)
        self.refresh_steps()

    def next_step(self):
        keys = [s[0] for s in STEPS]
        if self._current is None:
            return
        i = keys.index(self._current.key)
        if i + 1 < len(keys):
            self.show_page(keys[i + 1])

    def refresh_steps(self):
        if self.project is None:
            return
        for key, b in self.step_buttons.items():
            try:
                st, tip = self.pages[key].status()
            except Exception:  # noqa: BLE001
                st, tip = "todo", ""
            b.set_state(st, tip)
            b.setChecked(self._current is self.pages[key])
        name = self.project.name + (" •" if self.project.dirty else "")
        self.proj_label.setText(name)
        self.setWindowTitle(f"{self.project.name} — {APP_NAME}")

    # -- project ---------------------------------------------------------------------------
    def set_project(self, p: Project, page: str | None = None):
        self.project = p
        self.results = None
        from stereotrack.core.pipeline import run_status
        done = [r for r in p.runs if run_status(r) == "complete" and os.path.isfile(os.path.join(r, "run.json"))]
        if done:
            try:
                from stereotrack.core.results import RunResults
                self.results = RunResults.load(done[-1])
            except Exception:  # noqa: BLE001
                self.results = None
        if p.path:
            self._add_recent(p.path)
        self.project_changed.emit()
        self.results_changed.emit()
        self.refresh_steps()
        missing = p.missing_videos()
        if missing:
            self.locate_videos(missing)
        if page is None:
            if not any(c.video for c in p.active_cameras):
                page = "videos"
            elif not p.points_complete():
                page = "points"
            elif self.results is not None:
                page = "results"
            else:
                page = "tune"
        self.show_page(page)

    def locate_videos(self, cams):
        from stereotrack.core.video import VIDEO_FILTER
        for c in cams:
            old = self.project.cameras[c - 1].video
            QMessageBox.information(self, "Video not found", f"Camera {c}'s video was not found:\n{old}\n\nPlease locate it.")
            f, _ = QFileDialog.getOpenFileName(self, f"Locate the Camera {c} video ({os.path.basename(old)})",
                                               self.project.folder, VIDEO_FILTER)
            if f:
                self.project.set_video(c, f)
        self.project_changed.emit()

    def new_project(self):
        if not self.maybe_save():
            return
        d = NewProjectDialog(self, self.settings.value("last_folder", ""))
        if d.exec() != QDialog.Accepted:
            return
        path = d.path()
        if os.path.exists(path) and QMessageBox.question(self, "Project exists", f"{path} exists. Replace it?") != QMessageBox.Yes:
            return
        p = Project(path=path, name=os.path.splitext(os.path.basename(path))[0])
        try:
            p.save()
        except OSError as e:
            self.error("Could not create the project", e)
            return
        self.settings.setValue("last_folder", os.path.dirname(os.path.dirname(path)))
        self.set_project(p, "videos")

    def open_project_dialog(self):
        if not self.maybe_save():
            return
        f, _ = QFileDialog.getOpenFileName(self, "Open project", self.settings.value("last_folder", ""),
                                           f"{APP_NAME} project (*{PROJECT_EXT})")
        if f:
            self.open_project(f)

    def open_project(self, path):
        try:
            p = Project.load(path)
        except Exception as e:  # noqa: BLE001
            self.error("Could not open the project", e)
            return
        self.settings.setValue("last_folder", os.path.dirname(os.path.dirname(path)))
        self.set_project(p)

    def save_project(self):
        if self.project is None:
            return True
        if not self.project.path:
            return self.save_project_as()
        try:
            self.project.save()
            self.statusBar().showMessage("Saved " + self.project.path, 4000)
        except Exception as e:  # noqa: BLE001
            self.error("Could not save the project", e)
            return False
        self.refresh_steps()
        return True

    def save_project_as(self):
        if self.project is None:
            return False
        f, _ = QFileDialog.getSaveFileName(self, "Save project as", self.project.path or "",
                                           f"{APP_NAME} project (*{PROJECT_EXT})")
        if not f:
            return False
        if not f.endswith(PROJECT_EXT):
            f += PROJECT_EXT
        self.project.path = f
        self.project.name = os.path.splitext(os.path.basename(f))[0]
        ok = self.save_project()
        if ok:
            self._add_recent(f)
        return ok

    def autosave(self):
        if self.project is not None and self.project.dirty and self.project.path:
            try:
                self.project.save()
                self.refresh_steps()
            except OSError:
                pass

    def mark_dirty(self):
        if self.project is not None:
            self.project.dirty = True
            self.refresh_steps()

    def maybe_save(self) -> bool:
        if self.project is None or not self.project.dirty:
            return True
        if self.project.path:
            return self.save_project()
        r = QMessageBox.question(self, "Unsaved project", "Save the current project?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save_project()
        return True

    def _add_recent(self, path):
        rec = [p for p in (self.settings.value("recent", []) or []) if p != path]
        rec.insert(0, path)
        self.settings.setValue("recent", rec[:10])

    def recent(self) -> list[str]:
        r = self.settings.value("recent", []) or []
        return [p for p in (r if isinstance(r, list) else [r]) if p]

    def _fill_recent(self):
        self.recent_menu.clear()
        for p in self.recent():
            a = self.recent_menu.addAction(p)
            a.triggered.connect(lambda _=False, p=p: self.maybe_save() and self.open_project(p))
        if not self.recent():
            self.recent_menu.addAction("(none)").setEnabled(False)

    def import_matlab(self):
        if not self.maybe_save():
            return
        from .pages.start import import_matlab_dialog
        p = import_matlab_dialog(self)
        if p is not None:
            self.set_project(p)

    def open_run_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Open a run folder (contains run.json)", self.project.runs_dir if self.project else "")
        if not d:
            return
        if not os.path.isfile(os.path.join(d, "run.json")):
            QMessageBox.warning(self, "Not a run folder", "That folder has no run.json.")
            return
        from stereotrack.core.results import RunResults
        try:
            self.results = RunResults.load(d)
        except Exception as e:  # noqa: BLE001
            self.error("Could not open the run", e)
            return
        if self.project is None:
            p = Project(name=os.path.basename(d))
            self.project = p
            self.project_changed.emit()
        self.results_changed.emit()
        self.show_page("results")

    def show_project_folder(self):
        if self.project and self.project.folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.project.folder))

    def calibration_wizard(self):
        from .calib_wizard import CalibrationWizard
        w = CalibrationWizard(self)
        if w.exec() == QDialog.Accepted and w.result_calibration is not None and self.project is not None:
            if QMessageBox.question(self, "Use calibration", "Use the new calibration in this project?") == QMessageBox.Yes:
                self.project.calibration = w.result_calibration
                self.mark_dirty()
                self.project_changed.emit()

    def convert_calibration(self):
        f, _ = QFileDialog.getOpenFileName(self, "MATLAB calibration (.mat with stereoParameters)", "", "MAT files (*.mat)")
        if not f:
            return
        from stereotrack.core.calibration import StereoCalibration
        try:
            cal = StereoCalibration.load(f)
        except Exception as e:  # noqa: BLE001
            self.error("Could not read the calibration", e)
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save calibration as JSON", os.path.splitext(f)[0] + ".json", "JSON (*.json)")
        if out:
            cal.save_json(out)
            self.statusBar().showMessage("Written " + out, 5000)

    def toggle_gpu(self, on):
        self.settings.setValue("gpu_video", bool(on))
        QMessageBox.information(self, "Video rendering", "Restart StereoTrack for the change to take effect.\n\n"
                                "The GPU draws full-resolution frames many times faster; switch it off only if videos "
                                "show as black or flicker (some remote-desktop sessions and virtual machines).")

    def open_guide(self):
        from .help import guide_path
        QDesktopServices.openUrl(QUrl.fromLocalFile(guide_path()))

    def show_shortcuts(self):
        QMessageBox.information(self, "Keyboard shortcuts", (
            "←/→  previous/next frame\nShift+←/→  ±10 frames\nPage Up/Down  ±100 frames\nHome/End  first/last frame\n"
            "N / Shift+N  next/previous flagged frame\nF  fit the view\nMouse wheel  zoom;  right-drag  pan;  double-click  fit\n"
            "Ctrl+S  save;  Ctrl+O  open;  Ctrl+N  new project"))

    def about(self):
        QMessageBox.about(self, f"About {APP_NAME}", (
            f"<h3>{APP_NAME} {__version__}</h3>"
            "<p>Sub-pixel template-matching tracking for one or two synchronized cameras, from video to millimetres.</p>"
            "<p>A Python translation of the LE-RRO lab's MATLAB tracker (TM_Step1–3, mk04, known-motion, noise and "
            "comparison scripts), verified against the lab's stored MATLAB runs.</p>"
            "<p>Built with Python, NumPy, SciPy, OpenCV, Qt (PySide6), pyqtgraph and matplotlib.</p>"))

    # -- helpers --------------------------------------------------------------------------
    def error(self, title, exc, tb=None):
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle(title)
        msg.setText(f"<b>{title}</b><br><br>{exc}")
        details = tb if tb is not None else (traceback.format_exc() if isinstance(exc, BaseException) else "")
        if details and details.strip() != "NoneType: None":
            msg.setDetailedText(details)
        msg.exec()

    def closeEvent(self, ev):
        from .workers import running_tasks, stop_all_tasks
        busy = running_tasks()
        if busy:
            names = ", ".join(sorted({t.name for t in busy}))
            if QMessageBox.question(self, "Work in progress", f"Still running: {names}.\n\nCancel it and quit?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                ev.ignore()
                return
        if not self.maybe_save():
            ev.ignore()
            return
        self.statusBar().showMessage("Stopping background work…")
        QApplication.processEvents()
        stop_all_tasks()
        for p in self.pages.values():
            if hasattr(p, "shutdown"):
                p.shutdown()
        ev.accept()

    def open_log_folder(self):
        from .diagnostics import log_dir
        QDesktopServices.openUrl(QUrl.fromLocalFile(log_dir()))


def main_window_instance() -> MainWindow | None:
    for w in QApplication.topLevelWidgets():
        if isinstance(w, MainWindow):
            return w
    return None
