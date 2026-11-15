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
from .widgets import ElidedLabel, app_settings, button, icon_button, label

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
    """One step in the sidebar: a status badge (number, ✓ or !) on a
    connector line, the step name and its status in small text."""

    BADGE = 26

    def __init__(self, n, title, sub, first=False, last=False, icon=None):
        super().__init__()
        self.n, self.title, self.sub, self.icon = n, title, sub, icon
        self.first, self.last = first, last
        self.state, self.tip = "todo", ""
        self._hover = False
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(56)
        self.setAccessibleName(title)
        self.setStyleSheet("QPushButton { border: none; background: transparent; min-height: 56px; max-height: 56px; padding: 0; }")
        self.set_state("todo")

    def set_state(self, state, tip=""):
        self.state, self.tip = state, tip
        self.setText("")
        self.setToolTip((self.sub + ("\n" + tip if tip else "")).strip())
        self.setEnabled(state != "locked")
        self.update()

    def enterEvent(self, ev):
        self._hover = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover = False
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, ev):
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QFont, QPainter, QPen

        from .icons import pixmap
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        sel = self.isChecked()
        locked = self.state == "locked"
        if sel or (self._hover and not locked):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.ACCENT_SOFT if sel else theme.BG3))
            p.drawRoundedRect(QRectF(r.adjusted(10, 3, -10, -3)), 9, 9)
        B = self.BADGE
        cx, cy = 22 + B / 2, r.height() / 2
        line = QColor(theme.OK if self.state == "done" else theme.BORDER2)
        p.setPen(QPen(line, 2))
        if not self.first:
            p.drawLine(int(cx), 0, int(cx), int(cy - B / 2 - 3))
        if not self.last:
            p.drawLine(int(cx), int(cy + B / 2 + 3), int(cx), r.height())
        badge = QRectF(cx - B / 2, cy - B / 2, B, B)
        if sel:
            fill, edge, fg = theme.ACCENT_FILL, theme.ACCENT_FILL, "#ffffff"
        elif self.state == "done":
            fill, edge, fg = theme.OK_SOFT, theme.OK, theme.OK
        elif self.state == "warn":
            fill, edge, fg = theme.WARN_SOFT, theme.WARN, theme.WARN
        elif locked:
            fill, edge, fg = theme.BG2, theme.BORDER2, theme.FG_FAINT
        else:
            fill, edge, fg = theme.BG3, "#4a5161", theme.FG_DIM
        p.setPen(QPen(QColor(edge), 1.5))
        p.setBrush(QColor(fill))
        p.drawEllipse(badge)
        if self.state == "done" and not sel:
            pm = pixmap("check", fg, 14)
            p.drawPixmap(int(cx - 7), int(cy - 7), pm)
        elif self.state == "warn" and not sel:
            pm = pixmap("alert", fg, 14)
            p.drawPixmap(int(cx - 7), int(cy - 7.5), pm)
        elif self.icon:
            p.drawPixmap(int(cx - 7), int(cy - 7), pixmap(self.icon, fg, 14))
        else:
            f = QFont(self.font())
            f.setPointSizeF(9)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(fg))
            p.drawText(badge, Qt.AlignCenter, str(self.n))
        tx = int(cx + B / 2 + 12)
        tw = r.width() - tx - 16
        f = QFont(self.font())
        f.setPointSizeF(10.5)
        f.setWeight(QFont.DemiBold if sel else QFont.Medium)
        p.setFont(f)
        p.setPen(QColor(theme.FG_FAINT if locked else theme.FG))
        status = self.tip or self.sub
        fm = p.fontMetrics()
        p.drawText(QRectF(tx, cy - fm.height() + 1, tw, fm.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   fm.elidedText(self.title, Qt.ElideRight, tw))
        f2 = QFont(self.font())
        f2.setPointSizeF(8.5)
        p.setFont(f2)
        fm2 = p.fontMetrics()
        col = {"done": theme.FG_DIM, "warn": theme.WARN}.get(self.state, theme.FG_FAINT)
        p.setPen(QColor(col))
        p.drawText(QRectF(tx, cy + 2, tw, fm2.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   fm2.elidedText(status, Qt.ElideRight, tw))
        p.end()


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
        self.settings = app_settings()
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
        from .pages.batch import BatchPage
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
        self.rail.setObjectName("rail")
        self.rail.setFixedWidth(250)
        self.rail.setStyleSheet(f"QWidget#rail {{ background: {theme.BG2}; border-right: 1px solid {theme.BORDER}; }}")
        rl = QVBoxLayout(self.rail)
        rl.setContentsMargins(0, 18, 0, 12)
        rl.setSpacing(0)
        brand = QHBoxLayout()
        brand.setContentsMargins(20, 0, 16, 0)
        brand.setSpacing(10)
        from .icon import render
        logo = label("")
        logo.setPixmap(render(30))
        brand.addWidget(logo)
        bn = label(APP_NAME, wrap=False)
        bn.setStyleSheet("font-size: 12.5pt; font-weight: 700;")
        brand.addWidget(bn, 1)
        rl.addLayout(brand)
        rl.addSpacing(18)
        proj = QWidget()
        proj.setObjectName("projBox")
        proj.setStyleSheet(f"QWidget#projBox {{ background: {theme.BG3}; border: 1px solid {theme.BORDER}; "
                           f"border-radius: 10px; }}")
        pl = QVBoxLayout(proj)
        pl.setContentsMargins(12, 9, 12, 10)
        pl.setSpacing(2)
        pl.addWidget(label("PROJECT", caption=True, wrap=False))
        self.proj_label = ElidedLabel("")
        self.proj_label.setStyleSheet("font-weight: 600; font-size: 10.5pt;")
        pl.addWidget(self.proj_label)
        pw = QHBoxLayout()
        pw.setContentsMargins(12, 0, 12, 0)
        pw.addWidget(proj)
        rl.addLayout(pw)
        rl.addSpacing(16)
        cap = label("WORKFLOW", caption=True, wrap=False)
        cap.setContentsMargins(22, 0, 0, 6)
        rl.addWidget(cap)
        self.step_buttons: dict[str, StepButton] = {}
        for i, (key, title, sub) in enumerate(STEPS):
            b = StepButton(i + 1, title, sub, first=i == 0, last=i == len(STEPS) - 1)
            b.clicked.connect(lambda _=False, k=key: self.show_page(k))
            rl.addWidget(b)
            self.step_buttons[key] = b
        rl.addSpacing(14)
        cap = label("MANY VIDEOS", caption=True, wrap=False)
        cap.setContentsMargins(22, 0, 0, 6)
        rl.addWidget(cap)
        b = StepButton(0, "Batch tracking", "Track many videos with these points", first=True, last=True, icon="film")
        b.clicked.connect(lambda _=False: self.show_page("batch"))
        rl.addWidget(b)
        self.step_buttons["batch"] = b
        rl.addStretch(1)
        foot = QHBoxLayout()
        foot.setContentsMargins(16, 0, 12, 0)
        foot.setSpacing(2)
        ver = label(f"v{__version__}", dim=True, wrap=False)
        foot.addWidget(ver, 1)
        foot.addWidget(icon_button("help", "User guide (F1)", self.open_guide))
        foot.addWidget(icon_button("log", "Open log folder", self.open_log_folder))
        rl.addLayout(foot)
        h.addWidget(self.rail)
        self.stack = QStackedWidget()
        self.stack.setObjectName("pages")
        h.addWidget(self.stack, 1)
        self.setCentralWidget(central)
        self.start = StartPage(self)
        self.stack.addWidget(self.start)
        for cls in (VideosPage, CalibrationPage, PointsPage, TunePage, TrackPage, ResultsPage, AnalyzePage, BatchPage):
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
        self._act(t, "Batch tracking", self.batch_tracking)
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
        if self._current is None or self._current.key not in keys:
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
        if self._current is not None:                  # entered again even if it is the same page: new project
            self._current.on_leave()
            self._current = None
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

    def batch_tracking(self):
        p = self.project
        if p is None or not p.points_complete():
            QMessageBox.information(self, "Batch tracking", "Open a project and place every point in every camera first "
                                    "(step 3): those points are the template the batch looks for in each video.")
            return
        self.show_page("batch")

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
