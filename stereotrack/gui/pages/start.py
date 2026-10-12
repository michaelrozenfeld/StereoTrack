"""Start screen: new, open, recent, import from MATLAB."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem, QMessageBox,
                               QVBoxLayout, QWidget)

from stereotrack import APP_NAME
from stereotrack.core.project import PROJECT_EXT, Project

from ..icon import render
from ..widgets import Card, button, label


class StartPage(QWidget):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        outer = QVBoxLayout(self)
        outer.setContentsMargins(60, 40, 60, 40)
        head = QHBoxLayout()
        ic = label("")
        ic.setPixmap(render(84))
        head.addWidget(ic)
        tl = QVBoxLayout()
        tl.addWidget(label(APP_NAME, h1=True))
        tl.addWidget(label("Load one or two synchronized videos, click the points you care about, and get sub-pixel 2D "
                           "tracks and millimetre 3D trajectories, with every frame accounted for.", dim=True))
        head.addLayout(tl, 1)
        outer.addLayout(head)
        outer.addSpacing(20)
        grid = QGridLayout()
        grid.setSpacing(16)
        c1 = Card("Start")
        c1.lay.addWidget(label("A project keeps videos, calibration, points, settings and runs together.", dim=True))
        c1.lay.addWidget(button("＋  New project…", primary=True, slot=ctx.new_project))
        c1.lay.addWidget(button("Open project…", slot=ctx.open_project_dialog))
        c1.lay.addStretch(1)
        c2 = Card("Bring existing work")
        c2.lay.addWidget(label("Continue from the lab's MATLAB tools: a TMResults.mat, or TMConfig_Cam1/Cam2.mat "
                               "(and the stereo calibration). Points, settings and record rate are carried over.", dim=True))
        c2.lay.addWidget(button("Import MATLAB TMConfig / TMResults…", slot=ctx.import_matlab))
        c2.lay.addWidget(button("Open a run folder…", slot=ctx.open_run_folder))
        c2.lay.addStretch(1)
        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        c3 = Card("Recent projects")
        self.recent = QListWidget()
        self.recent.itemActivated.connect(self._open_recent)
        self.recent.setMinimumHeight(180)
        c3.lay.addWidget(self.recent)
        grid.addWidget(c3, 1, 0, 1, 2)
        outer.addLayout(grid)
        how = Card("How it works")
        how.lay.addWidget(label(
            "<b>1 Videos</b> → <b>2 Calibration</b> → <b>3 Points</b> (click each marker; it snaps to the centre) → "
            "<b>4 Preview &amp; tune</b> (scrub to the hardest frames; what you see is what you get) → <b>5 Track</b> → "
            "<b>6 Results</b> (every frame's status, plain-language warnings, exports in ProAnalyst TXT, CSV and MATLAB "
            "formats) → <b>7 Analyze</b> (3D, rigid body tilt and workspace volume, known-motion check, noise, "
            "comparison with another tracker).", rich=True))
        outer.addWidget(how)
        outer.addStretch(1)

    def on_enter(self):
        self.recent.clear()
        for p in self.ctx.recent():
            it = QListWidgetItem(f"{os.path.splitext(os.path.basename(p))[0]}      {p}")
            it.setData(Qt.UserRole, p)
            if not os.path.isfile(p):
                it.setForeground(Qt.gray)
                it.setToolTip("File not found")
            self.recent.addItem(it)
        if not self.ctx.recent():
            it = QListWidgetItem("No recent projects yet")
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
