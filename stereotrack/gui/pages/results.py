"""Step 6: results — overview, plain-language advice, review player, plots, exports."""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QMenu, QMessageBox, QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from stereotrack.core.gapfill import nan_runs
from stereotrack.core.results import RunResults
from stereotrack.core.summary import diagnose
from stereotrack.core.tracker import FLAG_NAMES
from stereotrack.core.video import FrameSource

from .. import theme
from ..main_window import Page
from ..widgets import Card, ElidedLabel, PageHeader, Timeline, VideoView, banner, button, label

LEVEL_COL = {"ok": theme.OK, "info": theme.INFO, "warning": theme.WARN, "problem": theme.BAD}


class Kpi(QFrame):
    def __init__(self, title):
        super().__init__()
        self.setProperty("card", True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 10, 16, 12)
        lay.setSpacing(2)
        lay.addWidget(label(title.upper(), caption=True))
        self.v = label("–", wrap=False)
        self.v.setStyleSheet("font-size: 18pt; font-weight: 600;")
        lay.addWidget(self.v)

    def set(self, text, level="ok"):
        self.v.setText(text)
        self.v.setStyleSheet(f"font-size: 18pt; font-weight: 600; color: {LEVEL_COL.get(level, theme.FG)};")


def _plot(title="", ylabel="", xlabel="Frame") -> pg.PlotWidget:
    w = pg.PlotWidget()
    w.showGrid(x=True, y=True, alpha=0.2)
    w.setLabel("left", ylabel)
    w.setLabel("bottom", xlabel)
    if title:
        w.setTitle(title, color=theme.FG_DIM, size="10pt")
    w.addLegend(offset=(-10, 10))
    w.setMinimumHeight(200)
    return w


class ResultsPage(Page):
    key = "results"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.R: RunResults | None = None
        self.sources: dict[int, FrameSource] = {}
        self._recon = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 16)
        top = QHBoxLayout()
        top.addWidget(PageHeader(6, "Results"))
        top.addSpacing(16)
        self.run_box = QComboBox()
        self.run_box.setMinimumWidth(280)
        self.run_box.activated.connect(self._pick_run)
        top.addWidget(label("Run", dim=True, wrap=False))
        top.addWidget(self.run_box)
        top.addStretch(1)
        top.addWidget(button("Open run folder", icon="folder", slot=self.open_folder))
        exp = button("Export", icon="export")
        m = QMenu(exp)
        for text, fn in (("ProAnalyst TXT (raw) to a folder…", lambda: self.export_txt(False)),
                         ("ProAnalyst TXT (gap-filled) to a folder…", lambda: self.export_txt(True)),
                         ("3D reconstruction (mk04 CSV, MAT, figures)", self.export_3d),
                         ("Every frame as CSV…", self.export_csv),
                         ("TMResults.mat for MATLAB…", self.export_mat),
                         ("Run summary (RunSummary.txt)", self.open_summary)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            m.addAction(a)
        exp.setMenu(m)
        top.addWidget(exp)
        top.addWidget(button("Analyze", primary=True, icon="arrow_right", slot=lambda: ctx.show_page("analyze")))
        lay.addLayout(top)
        self.empty = label("No run yet. Track the videos in step 5, or open a run folder from the File menu.", dim=True)
        lay.addWidget(self.empty)
        self.body = QSplitter(Qt.Vertical)
        lay.addWidget(self.body, 1)

        over = QWidget()
        ol = QVBoxLayout(over)
        ol.setContentsMargins(0, 0, 0, 0)
        kp = QHBoxLayout()
        self.k_rate = Kpi("lowest tracking rate")
        self.k_gaps = Kpi("gaps (NaN runs)")
        self.k_flags = Kpi("flagged point-frames")
        self.k_epi = Kpi("epipolar median (worst point)")
        self.k_warn = Kpi("warnings")
        for k in (self.k_rate, self.k_gaps, self.k_flags, self.k_epi, self.k_warn):
            kp.addWidget(k)
        ol.addLayout(kp)
        mid = QHBoxLayout()
        mid.setSpacing(10)
        # one rich-text view for all advice items: separate word-wrapped labels
        # in a scroll area get wrong heights and overlap
        self.advice = QTextBrowser()
        self.advice.setOpenExternalLinks(True)
        self.advice.setMinimumWidth(420)
        self.advice.setStyleSheet(f"QTextBrowser {{ background: {theme.BG2}; border: 1px solid {theme.BORDER}; "
                                  f"border-radius: 10px; padding: 6px; }}")
        mid.addWidget(self.advice, 2)
        self.table = QTableWidget()
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        mid.addWidget(self.table, 3)
        ol.addLayout(mid)
        over.setMinimumHeight(250)
        self.body.addWidget(over)

        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._tab)
        self.body.addWidget(self.tabs)
        self.body.setStretchFactor(0, 0)
        self.body.setStretchFactor(1, 1)
        self.body.setSizes([300, 650])
        self.body.setChildrenCollapsible(False)
        # Review
        rev = QWidget()
        rl = QVBoxLayout(rev)
        rl.setContentsMargins(4, 4, 4, 4)
        vv = QHBoxLayout()
        self.views = {1: VideoView(), 2: VideoView()}
        for v in self.views.values():
            vv.addWidget(v)
        rl.addLayout(vv, 1)
        opts = QHBoxLayout()
        self.o_box = QCheckBox("Template box")
        self.o_box.setChecked(True)
        self.o_win = QCheckBox("Search window")
        self.o_trail = QCheckBox("Trails (±30 frames)")
        self.o_trail.setChecked(True)
        self.o_filled = QCheckBox("Show gap-filled positions")
        for w in (self.o_box, self.o_win, self.o_trail, self.o_filled):
            w.toggled.connect(lambda _: self._review(self.timeline.frame))
            opts.addWidget(w)
        self.frame_info = ElidedLabel("", dim=True)
        self.frame_info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        opts.addWidget(self.frame_info, 1)
        rl.addLayout(opts)
        self.timeline = Timeline(show_play=True)
        self.timeline.frame_changed.connect(self._review)
        self.timeline.next_problem.connect(self._problem)
        rl.addWidget(self.timeline)
        self.tabs.addTab(rev, "Review video")
        for seq, fn in (("Left", lambda: self.timeline.step(-1)), ("Right", lambda: self.timeline.step(1)),
                        ("Shift+Left", lambda: self.timeline.step(-10)), ("Shift+Right", lambda: self.timeline.step(10)),
                        ("PgUp", lambda: self.timeline.step(-100)), ("PgDown", lambda: self.timeline.step(100)),
                        ("N", lambda: self._problem(1)), ("Shift+N", lambda: self._problem(-1)),
                        ("Space", self.timeline.toggle_play)):
            sc = QShortcut(QKeySequence(seq), rev)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        # 2D tracks, quality, stereo, 3D
        self.tab2d = QWidget()
        self.l2d = QGridLayout(self.tab2d)
        self.tabs.addTab(self.tab2d, "2D tracks")
        self.tabq = QWidget()
        self.lq = QVBoxLayout(self.tabq)
        self.tabs.addTab(self.tabq, "Quality")
        self.tabs_stereo = QWidget()
        self.ls = QVBoxLayout(self.tabs_stereo)
        self.tabs.addTab(self.tabs_stereo, "Stereo checks")
        self.tab3d = QWidget()
        self.l3d = QHBoxLayout(self.tab3d)
        self.tabs.addTab(self.tab3d, "3D")
        self._built = set()
        ctx.results_changed.connect(self._results_changed)

    # -- data ----------------------------------------------------------------------------------
    def on_leave(self):
        self.timeline.pause()

    def _results_changed(self):
        self.timeline.pause()
        self.R = self.ctx.results
        self._recon = None
        self._built = set()
        for s in self.sources.values():
            s.close()
        self.sources = {}
        if self.isVisible():
            self.refresh()

    def on_enter(self):
        if self.R is not self.ctx.results:
            self._results_changed()
        self.refresh()

    def _pick_run(self, i):
        d = self.run_box.itemData(i)
        if not d or (self.R and os.path.normcase(d) == os.path.normcase(self.R.run_dir)):
            return
        try:
            self.ctx.results = RunResults.load(d)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not open the run", e)
            return
        self.ctx.results_changed.emit()

    def refresh(self):
        p = self.project
        self.run_box.blockSignals(True)
        self.run_box.clear()
        from stereotrack.core.pipeline import run_status
        runs = [r for r in (p.runs if p else []) if os.path.isfile(os.path.join(r, "run.json")) and run_status(r) == "complete"]
        if self.R and self.R.run_dir and all(os.path.normcase(self.R.run_dir) != os.path.normcase(r) for r in runs):
            runs.append(self.R.run_dir)
        for r in runs[::-1]:
            up = os.path.basename(os.path.dirname(r))
            self.run_box.addItem((up + " / " if up.startswith("Batch_") else "") + os.path.basename(r), r)
        if self.R:
            i = self.run_box.findData(self.R.run_dir)
            if i >= 0:
                self.run_box.setCurrentIndex(i)
        self.run_box.blockSignals(False)
        has = self.R is not None
        self.empty.setVisible(not has)
        self.body.setVisible(has)
        if not has:
            return
        self._overview()
        self._setup_review()
        self._tab(self.tabs.currentIndex())

    def _overview(self):
        R = self.R
        rates, gaps, flags = [], 0, 0
        for c in R.cams:
            a = c.flag != 8
            for m in range(R.M):
                am = a[:, m]
                if am.any():
                    rates.append(100 * np.mean(np.isfinite(c.X[am, m])))
                gaps += len(nan_runs(np.isnan(c.X[:, m]) & am))
                flags += int(np.count_nonzero((c.flag[:, m] > 0) & (c.flag[:, m] != 8)))
        low = min(rates) if rates else 0
        self.k_rate.set(f"{low:.1f}%", "ok" if low >= 99 else ("warning" if low >= 95 else "problem"))
        self.k_gaps.set(str(gaps), "ok" if gaps == 0 else "info")
        self.k_flags.set(str(flags), "ok" if flags == 0 else "info")
        if R.stereo:
            med = [np.nanmedian(R.epipolarPx[:, m]) for m in range(R.M) if np.isfinite(R.epipolarPx[:, m]).any()]
            worst = max(med) if med else float("nan")
            thr = R.params.get("epiThresholdPx", 5)
            self.k_epi.set(f"{worst:.2f} px", "ok" if worst <= 2 else ("warning" if worst <= thr else "problem"))
        else:
            self.k_epi.set("–", "info")
        self.k_warn.set(str(len(R.warnings)), "ok" if not R.warnings else "warning")
        items = []
        for a in diagnose(R):
            col = LEVEL_COL[a.level]
            act = (f"<div style='color:{theme.FG_DIM}; margin-top:3px'><b>What to do:</b> {a.action}</div>"
                   if a.action else "")
            items.append(f"<table width='100%' cellspacing=0 cellpadding=0 style='margin-bottom:8px'><tr>"
                         f"<td width=3 bgcolor='{col}'></td><td style='padding:4px 0 6px 10px'>"
                         f"<b style='color:{col}'>{a.title}</b><div style='margin-top:2px'>{a.detail}</div>{act}"
                         f"</td></tr></table>")
        self.advice.setHtml("".join(items))
        cols = ["Camera", "Point", "Tracked", "Gaps", "Longest", "NCC median", "NCC min", "Original tpl", "Current tpl"] + \
            [FLAG_NAMES[i] for i in range(1, 8)] + (["Epipolar median"] if R.stereo else [])
        rows = []
        for c in R.cams:
            for m, n in enumerate(R.point_names):
                a = c.flag[:, m] != 8
                g = nan_runs(np.isnan(c.X[:, m]) & a)
                src = c.templateSource[:, m]
                nt = max(int(np.count_nonzero(src)), 1)
                pk = c.peakNCC[a, m]
                cnt = np.bincount(c.flag[:, m].astype(int), minlength=9)
                row = [f"Cam{c.camera}", n, f"{100 * np.mean(np.isfinite(c.X[a, m])):.2f}%" if a.any() else "–", str(len(g)),
                       str(int((g[:, 1] - g[:, 0] + 1).max()) if len(g) else 0),
                       f"{np.nanmedian(pk):.3f}" if np.isfinite(pk).any() else "–",
                       f"{np.nanmin(pk):.3f}" if np.isfinite(pk).any() else "–",
                       f"{100 * np.sum(src == 1) / nt:.1f}%", f"{100 * np.sum(src == 2) / nt:.1f}%"] + \
                      [str(cnt[i]) for i in range(1, 8)]
                if R.stereo:
                    e = R.epipolarPx[:, m]
                    row.append(f"{np.nanmedian(e):.2f} px" if np.isfinite(e).any() else "–")
                rows.append(row)
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(cols)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                it = QTableWidgetItem(v)
                if j >= 9 and j < 16 and v != "0":
                    it.setForeground(pg.mkColor(theme.FLAG_COLORS[j - 8]))
                self.table.setItem(i, j, it)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    # -- review ------------------------------------------------------------------------------
    def _setup_review(self):
        R = self.R
        cams = [c.camera for c in R.cams]
        self.views[2].setVisible(2 in cams)
        n = max(c.n_frames for c in R.cams)
        self.timeline.set_range(n)
        rows, labels = [], []
        for c in R.cams:
            for m, name in enumerate(R.point_names):
                f = np.full(n, 255, np.uint8)
                f[:c.n_frames] = c.flag[:, m]
                if R.stereo:
                    nC = R.epipolarFlag.shape[0]
                    stereo_bad = (R.epipolarFlag[:, m] | R.reprojectionFlag[:, m]) & (f[:nC] == 0)
                    f[:nC][stereo_bad] = 1     # shown as 'review' colour
                rows.append(f)
                labels.append(f"Cam{c.camera} {name}")
        self.timeline.strip.set_flags(np.column_stack(rows), labels, n)
        self.timeline.set_frame(self.timeline.frame if self.timeline.frame < n else 0)
        for c in R.cams:
            if c.camera not in self.sources and os.path.isfile(c.video_path):
                try:
                    self.sources[c.camera] = FrameSource(c.video_path)
                except Exception:  # noqa: BLE001
                    pass
        fps = next((s.info.fps for s in self.sources.values() if s.info.fps), 0) or R.cams[0].record_rate_hz
        self.timeline.set_fps(fps)
        self._review(self.timeline.frame, fit=True)

    def _review(self, k, fit=False):
        R = self.R
        if R is None:
            return
        info = []
        for c in R.cams:
            v = self.views[c.camera]
            src = self.sources.get(c.camera)
            img = src.get(k) if src else None
            v.set_frame(img, fit=fit)
            v.clear_overlay()
            if k >= c.n_frames:
                continue
            X, Y = c.xy(self.o_filled.isChecked())
            for m, name in enumerate(R.point_names):
                col = self.project.points[m].color if self.project and m < len(self.project.points) else "#4cc9f0"
                if self.o_trail.isChecked():
                    a, b = max(0, k - 30), min(c.n_frames, k + 31)
                    v.add_line(X[a:b, m], Y[a:b, m], col, 1.0)
                if self.o_win.isChecked() and np.isfinite(c.searchHalfPx[k, m]):
                    r = c.searchHalfPx[k, m]
                    v.add_rect(c.predX[k, m] - r, c.predY[k, m] - r, 2 * r, 2 * r, "#ffff00", 1)
                fl = int(c.flag[k, m])
                if np.isfinite(X[k, m]):
                    if self.o_box.isChecked() and np.isfinite(c.templateBox[k, m, 0]):
                        b = c.templateBox[k, m]
                        v.add_rect(b[0], b[1], b[2], b[3], "#00ffff", 1.2)
                    interp = not np.isfinite(c.X[k, m])
                    v.add_cross(X[k, m], Y[k, m], "#f4a261" if interp else "#00ff00", 16)
                    txt = name + ("  (filled)" if interp else ("" if fl == 0 else f"  {FLAG_NAMES[fl]}"))
                    v.add_text(X[k, m] + 12, Y[k, m] - 12, txt, col)
                elif np.isfinite(c.predX[k, m]):
                    v.add_cross(c.predX[k, m], c.predY[k, m], theme.BAD, 14, diagonal=True)
                    v.add_text(c.predX[k, m] + 12, c.predY[k, m] - 12, f"{name}: {FLAG_NAMES[fl]}", theme.BAD)
                if fl not in (0, 8):
                    info.append(f"Cam{c.camera} {name}: {FLAG_NAMES[fl]}")
        if R.stereo and k < R.epipolarPx.shape[0]:
            for m, name in enumerate(R.point_names):
                if R.epipolarFlag[k, m]:
                    info.append(f"{name}: epipolar {R.epipolarPx[k, m]:.1f} px")
                if R.reprojectionFlag[k, m]:
                    info.append(f"{name}: reprojection {R.reprojectionPx[k, m]:.1f} px")
        t = k / R.cams[0].record_rate_hz
        self.frame_info.setText(f"t = {t:.4f} s   " + ("   ·   ".join(info) if info else "all points tracked"))

    def _problem(self, d):
        f = self.timeline.strip.flags
        if f is None:
            return
        k = self.timeline.frame
        bad = np.flatnonzero(np.any((f != 0) & (f != 255) & (f != 8), axis=1))
        nxt = bad[bad > k] if d > 0 else bad[bad < k][::-1]
        if nxt.size:
            self.timeline.set_frame(int(nxt[0]))
        else:
            self.ctx.statusBar().showMessage("No more flagged frames in that direction.", 4000)

    # -- plot tabs ---------------------------------------------------------------------------
    def _tab(self, i):
        if i != 0:
            self.timeline.pause()
        if self.R is None or i in self._built:
            return
        self._built.add(i)
        R = self.R
        cols = [self.project.points[m].color if self.project and m < len(self.project.points) else pg.intColor(m).name()
                for m in range(R.M)]
        if i == 1:
            for ci, c in enumerate(R.cams):
                for a, arr in enumerate((c.X, c.Y)):
                    w = _plot(f"Camera {c.camera} {'xy'[a]}", f"{'xy'[a]} (px)")
                    for m, n in enumerate(R.point_names):
                        w.plot(np.arange(c.n_frames), arr[:, m], pen=pg.mkPen(cols[m], width=1.2), name=n, connect="finite")
                    self.l2d.addWidget(w, a, ci)
        elif i == 2:
            for c in R.cams:
                w = _plot(f"Camera {c.camera} peak NCC", "peak NCC")
                for m, n in enumerate(R.point_names):
                    w.plot(np.arange(c.n_frames), c.peakNCC[:, m], pen=pg.mkPen(cols[m], width=1), name=n, connect="finite")
                w.addItem(pg.InfiniteLine(c.config.get("params", {}).get("nccMin", 0.7), angle=0,
                                          pen=pg.mkPen(theme.BAD, style=Qt.DashLine)))
                self.lq.addWidget(w)
            self.lq.addWidget(label("Template source per frame (grey = none, blue = original, orange = current), "
                                    "and the scale of the original template that matched best:", dim=True))
            for c in R.cams:
                w = _plot(f"Camera {c.camera} template scale", "scale")
                for m, n in enumerate(R.point_names):
                    w.plot(np.arange(c.n_frames), c.originalTemplateScale[:, m], pen=pg.mkPen(cols[m], width=1), name=n,
                           connect="finite")
                self.lq.addWidget(w)
        elif i == 3:
            if not R.stereo:
                self.ls.addWidget(label("No stereo checks: one camera or no calibration.", dim=True))
                return
            for arr, thr, title in ((R.epipolarPx, R.params.get("epiThresholdPx", 5), "Epipolar distance (px)"),
                                    (R.reprojectionPx, R.params.get("reprojThresholdPx", 2), "Reprojection error (px)")):
                w = _plot(title, "px")
                for m, n in enumerate(R.point_names):
                    w.plot(np.arange(arr.shape[0]), arr[:, m], pen=pg.mkPen(cols[m], width=1), name=n, connect="finite")
                w.addItem(pg.InfiniteLine(thr, angle=0, pen=pg.mkPen(theme.BAD, style=Qt.DashLine)))
                self.ls.addWidget(w)
            self.ls.addWidget(label("A large, nearly constant epipolar distance on every frame points to the calibration; "
                                    "spikes on some frames point to a wrong spot in one camera or a sync problem.", dim=True))
        elif i == 4:
            self._build_3d(cols)

    def _build_3d(self, cols):
        R = self.R
        if not R.stereo:
            self.l3d.addWidget(label("3D needs two cameras and a calibration.", dim=True))
            return
        from stereotrack.core.reconstruct import compute_3d
        try:
            self._recon = compute_3d(R)
        except Exception as e:  # noqa: BLE001
            self.l3d.addWidget(label(f"3D reconstruction failed: {e}", dim=True))
            return
        units = (R.calibration or {}).get("units", "mm")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(6, 5), facecolor=theme.BG)
        ax = fig.add_subplot(projection="3d")
        ax.set_facecolor(theme.BG)
        for m, (n, r) in enumerate(self._recon.items()):
            ax.plot(r["X"], r["Y"], r["Z"], lw=1.0, color=cols[m], label=n)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.label.set_color(theme.FG_DIM)
            a.set_tick_params(colors=theme.FG_DIM)
            a.set_pane_color((0.15, 0.16, 0.19, 1))
        ax.set_xlabel(f"X ({units})")
        ax.set_ylabel(f"Y ({units})")
        ax.set_zlabel(f"Z ({units})")
        from stereotrack.core.qcplots import _equal_3d
        _equal_3d(ax, list(self._recon.values()))
        leg = ax.legend(facecolor=theme.BG2, edgecolor=theme.BORDER)
        for t in leg.get_texts():
            t.set_color(theme.FG)
        canvas = FigureCanvasQTAgg(fig)
        canvas.setMinimumWidth(420)
        self.l3d.addWidget(canvas, 1)
        right = QVBoxLayout()
        for a in "XYZ":
            w = _plot(f"{a} vs time", f"{a} ({units})", "Time (s)")
            for m, (n, r) in enumerate(self._recon.items()):
                w.plot(r["time"], r[a], pen=pg.mkPen(cols[m], width=1), name=n)
            right.addWidget(w)
        rw = QWidget()
        rw.setLayout(right)
        self.l3d.addWidget(rw, 1)

    # -- exports -------------------------------------------------------------------------------
    def open_folder(self):
        if self.R:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.R.run_dir))

    def open_summary(self):
        if self.R:
            f = os.path.join(self.R.run_dir, "RunSummary.txt")
            if os.path.isfile(f):
                QDesktopServices.openUrl(QUrl.fromLocalFile(f))

    def export_txt(self, filled):
        if not self.R:
            return
        d = QFileDialog.getExistingDirectory(self, "Folder for the TXT files", self.R.run_dir)
        if not d:
            return
        from stereotrack.core.proanalyst import write_txt
        for c in self.R.cams:
            X, Y = c.xy(filled)
            for m, n in enumerate(self.R.point_names):
                write_txt(os.path.join(d, f"Cam{c.camera}_{n}.txt"), c.video_path, c.record_rate_hz, n, X[:, m], Y[:, m])
        self.ctx.statusBar().showMessage(f"TXT files written to {d}", 6000)

    def export_3d(self):
        if not self.R or not self.R.stereo:
            QMessageBox.information(self, "3D", "3D needs two cameras and a calibration.")
            return
        from stereotrack.core.reconstruct import reconstruct_run
        try:
            out = reconstruct_run(self.R)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("3D reconstruction failed", e)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(out))

    def export_csv(self):
        if not self.R:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Every frame as CSV", os.path.join(self.R.run_dir, "PerFrame.csv"), "CSV (*.csv)")
        if not f:
            return
        from stereotrack.core.reconstruct import write_csv
        cols, data = self.R.frame_table(self.o_filled.isChecked())
        write_csv(f, cols, data, int_cols=("Frame",) + tuple(c for c in cols if c.endswith("_flag")))
        self.ctx.statusBar().showMessage("Written " + f, 6000)

    def export_mat(self):
        if not self.R:
            return
        f, _ = QFileDialog.getSaveFileName(self, "TMResults.mat", os.path.join(self.R.run_dir, "TMResults.mat"), "MAT (*.mat)")
        if not f:
            return
        try:
            self.R.export_matlab(f)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Export failed", e)
            return
        self.ctx.statusBar().showMessage("Written " + f, 6000)

    def status(self):
        if self.ctx.results is None:
            return ("locked" if not (self.project and self.project.points_complete()) else "todo"), "No run yet"
        return "done", os.path.basename(self.ctx.results.run_dir)

    def shutdown(self):
        for s in self.sources.values():
            s.close()
