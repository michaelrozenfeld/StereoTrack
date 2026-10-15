"""Start screen: new, open, recent, import from MATLAB."""
from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from stereotrack import APP_NAME
from stereotrack.core.project import PROJECT_EXT, Project

from .. import theme
from ..icon import render
from ..icons import pixmap
from ..widgets import Card, ElidedLabel, label


class ActionTile(QPushButton):
    """Large clickable tile: icon, title and one line of explanation."""

    def __init__(self, icon_name, title, text, slot, primary=False):
        super().__init__()
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setAccessibleName(title)
        bg, hov, edge = ((theme.ACCENT_SOFT, "#1b3152", "#24426b") if primary else (theme.BG2, theme.BG3, theme.BORDER))
        self.setStyleSheet(f"QPushButton {{ background: {bg}; border: 1px solid {edge}; border-radius: 14px; text-align: left; }}"
                           f"QPushButton:hover {{ background: {hov}; border-color: {theme.ACCENT if primary else theme.BORDER2}; }}"
                           f"QPushButton:pressed {{ background: {theme.BG4}; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(4)
        ic = QLabel()
        ic.setPixmap(pixmap(icon_name, theme.ACCENT, 22))
        t = label(title, wrap=False)
        t.setStyleSheet("font-size: 11pt; font-weight: 600;")
        d = label(text, dim=True)
        for w in (ic, t, d):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            v.addWidget(w)
        v.addStretch(1)
        self.clicked.connect(slot)


class StartPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        top = QVBoxLayout(self)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(scroll)
        wrap = QHBoxLayout(body)
        wrap.setContentsMargins(40, 36, 40, 36)
        col = QWidget()
        col.setMaximumWidth(1100)
        wrap.addStretch(1)
        wrap.addWidget(col, 20)
        wrap.addStretch(1)
        outer = QVBoxLayout(col)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(18)
        head = QHBoxLayout()
        head.setSpacing(18)
        ic = label("")
        ic.setPixmap(render(72))
        head.addWidget(ic, 0, Qt.AlignTop)
        tl = QVBoxLayout()
        tl.setSpacing(4)
        tl.addWidget(label("WELCOME", eyebrow=True))
        title = label(APP_NAME, wrap=False)
        title.setStyleSheet("font-size: 24pt; font-weight: 700;")
        tl.addWidget(title)
        tl.addWidget(label("Load one or two synchronized videos, click the points you care about, and get sub-pixel 2D "
                           "tracks and millimetre 3D trajectories, with every frame accounted for.", dim=True))
        head.addLayout(tl, 1)
        outer.addLayout(head)
        outer.addSpacing(6)
        grid = QGridLayout()
        grid.setSpacing(12)
        tiles = [
            ("plus", "New project", "Start from your videos. A project keeps videos, calibration, points, settings and "
             "runs together.", ctx.new_project, True),
            ("open", "Open project", "Continue a StereoTrack project (.stproj).", ctx.open_project_dialog, False),
            ("import", "Import from MATLAB", "TMResults.mat, or TMConfig_Cam1/Cam2.mat and the stereo calibration. "
             "Points, settings and record rate are carried over.", ctx.import_matlab, False),
            ("folder", "Open a run folder", "Look at the results of an earlier run.", ctx.open_run_folder, False),
        ]
        for i, (icn, t, d, slot, prim) in enumerate(tiles):
            grid.addWidget(ActionTile(icn, t, d, slot, prim), 0, i)
        outer.addLayout(grid)
        c3 = Card("Recent projects", icon="log")
        self.recent = QListWidget()
        self.recent.itemActivated.connect(self._open_recent)
        self.recent.itemClicked.connect(self._open_recent)
        self.recent.setMinimumHeight(200)
        self.recent.setCursor(Qt.PointingHandCursor)
        self.recent.setStyleSheet("QListWidget { background: transparent; border: none; padding: 0; }"
                                  "QListWidget::item { padding: 0 6px; }")
        c3.lay.addWidget(self.recent)
        outer.addWidget(c3)
        how = Card("How it works", icon="info")
        flow = QHBoxLayout()
        flow.setSpacing(8)
        steps = [("Videos", "one or two cameras"), ("Calibration", "stereo or 2D scale"), ("Points", "click; snaps to the centre"),
                 ("Preview & tune", "check the hardest frames"), ("Track", "every frame"),
                 ("Results", "status, warnings, exports"), ("Analyze", "3D, rigid body, noise")]
        for i, (t, d) in enumerate(steps):
            box = QFrame()
            box.setProperty("tile", True)
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 8, 10, 9)
            bl.setSpacing(1)
            bl.addWidget(label(f"{i + 1}", eyebrow=True, wrap=False))
            tt = label(t, wrap=False)
            tt.setStyleSheet("font-weight: 600;")
            bl.addWidget(tt)
            bl.addWidget(label(d, dim=True))
            bl.addStretch(1)
            flow.addWidget(box, 1)
        how.lay.addLayout(flow)
        outer.addWidget(how)
        outer.addStretch(1)

    def on_enter(self):
        self.recent.clear()
        for p in self.ctx.recent():
            name = os.path.splitext(os.path.basename(p))[0]
            ok = os.path.isfile(p)
            it = QListWidgetItem()
            it.setData(Qt.UserRole, p)
            w = QWidget()
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            h = QHBoxLayout(w)
            h.setContentsMargins(4, 0, 4, 0)
            h.setSpacing(12)
            ic = QLabel()
            ic.setPixmap(pixmap("folder", theme.ACCENT if ok else theme.FG_FAINT, 18))
            h.addWidget(ic)
            n = label(name, wrap=False)
            n.setStyleSheet(f"font-weight: 600; color: {theme.FG if ok else theme.FG_FAINT};")
            h.addWidget(n)
            path = ElidedLabel(p if ok else p + "   (not found)", dim=True)
            h.addWidget(path, 1)
            it.setSizeHint(QSize(0, 40))
            if not ok:
                it.setToolTip("File not found")
            self.recent.addItem(it)
            self.recent.setItemWidget(it, w)
        if not self.ctx.recent():
            it = QListWidgetItem("No recent projects yet. Create one with New project.")
            it.setFlags(Qt.NoItemFlags)
            self.recent.addItem(it)

    def _open_recent(self, it):
        p = it.data(Qt.UserRole)
        if p and os.path.isfile(p):
            self.ctx.open_project(p)


def import_matlab_dialog(parent) -> Project | None:
    """Ask for TMResults.mat or TMConfig files, then where to save the project."""
    from stereotrack.core import matlab_io as mio
    files, _ = QFileDialog.getOpenFileNames(parent, "Select TMResults.mat, or TMConfig_Cam1.mat (and TMConfig_Cam2.mat)",
                                            parent.settings.value("last_folder", ""), "MATLAB files (*.mat)")
    if not files:
        return None
    try:
        if len(files) == 1 and os.path.basename(files[0]).lower().startswith("tmresults"):
            R = mio.load_tmresults(files[0])
            cfgs, cal = R["config"], R["calibrationFile"]
            ref = [os.path.abspath(files[0])] * len(cfgs)
            run_params = R["params"]
        else:
            cfgs = [mio.load_tmconfig(f) for f in files]
            ref = [os.path.abspath(f) for f in files]
            cal, run_params = None, None
            if len(cfgs) == 2:
                f, _ = QFileDialog.getOpenFileName(parent, "Stereo calibration (.mat with stereoParameters) — Cancel to skip",
                                                   os.path.dirname(files[0]), "Calibration (*.mat *.json)")
                cal = f or None
    except Exception as e:  # noqa: BLE001
        parent.error("Could not read the MATLAB file", e)
        return None
    default_dir = os.path.dirname(os.path.dirname(files[0]))
    name = "Imported " + os.path.basename(os.path.dirname(files[0]))
    path, _ = QFileDialog.getSaveFileName(parent, "Save the new project as", os.path.join(default_dir, name + PROJECT_EXT),
                                          f"{APP_NAME} project (*{PROJECT_EXT})")
    if not path:
        return None
    try:
        p = Project.from_matlab_configs(cfgs, cal, ref, project_path=path)
        if run_params:
            p.run_settings.maxGap = run_params["maxGap"]
            p.run_settings.epiThresholdPx = run_params["epiThresholdPx"]
            p.run_settings.reprojThresholdPx = run_params["reprojThresholdPx"]
            p.run_settings.exportTracks = run_params["exportTracks"]
        p.save()
    except Exception as e:  # noqa: BLE001
        parent.error("Could not create the project", e)
        return None
    if cal and p.calibration is None:
        QMessageBox.information(parent, "Calibration not found",
                                f"The calibration used in MATLAB was not found:\n{cal}\n\nLoad it in step 2.")
    return p
