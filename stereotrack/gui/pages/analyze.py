"""Step 7: analyses on the current run."""
from __future__ import annotations

import datetime as _dt
import glob
import os

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QLineEdit,
                               QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar, QScrollArea, QSplitter,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from .. import theme
from ..main_window import Page
from ..widgets import Card, Collapsible, PageHeader, banner, button, dspin, ispin, label
from ..workers import Task


class Thumb(QToolButton):
    def __init__(self, path):
        super().__init__()
        self.path = path
        pm = QPixmap(path)
        self.setIcon(pm.scaled(260, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.setIconSize(pm.scaled(260, 180, Qt.KeepAspectRatio).size())
        self.setToolTip(os.path.basename(path) + " — click to open")
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setText(os.path.splitext(os.path.basename(path))[0])
        self.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))


class AnalysisPanel(QWidget):
    title = ""
    short = ""
    blurb = ""
    needs_stereo = True
    needs_points = 1

    def __init__(self, page: "AnalyzePage"):
        super().__init__()
        self.page = page
        self.task = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(18, 4, 18, 18)
        self.lay.addWidget(label(self.title, h2=True))
        self.lay.addWidget(label(self.blurb, dim=True))
        self.form_card = Card()
        self.form = QFormLayout()
        self.form_card.lay.addLayout(self.form)
        self.adv = Collapsible("Advanced")
        self.adv_form = QFormLayout()
        w = QWidget()
        w.setLayout(self.adv_form)
        self.adv.add(w)
        self.form_card.lay.addWidget(self.adv)
        row = QHBoxLayout()
        self.run_btn = button("Run analysis", primary=True, slot=self.run)
        row.addWidget(self.run_btn)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        row.addWidget(self.bar, 1)
        row.addStretch(1)
        self.form_card.lay.addLayout(row)
        self.lay.addWidget(self.form_card)
        self.result_card = Card("Result")
        self.headline = label("")
        self.headline.setStyleSheet("font-size: 12.5pt;")
        self.result_card.lay.addWidget(self.headline)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMinimumHeight(220)
        f = self.text.font()
        f.setFamily("Consolas")
        self.text.setFont(f)
        self.result_card.lay.addWidget(self.text)
        self.thumbs = QGridLayout()
        self.result_card.lay.addLayout(self.thumbs)
        self.folder_btn = button("Open output folder", slot=self.open_folder)
        self.result_card.lay.addWidget(self.folder_btn, 0, Qt.AlignLeft)
        self.result_card.setVisible(False)
        self.lay.addWidget(self.result_card)
        self.lay.addStretch(1)
        self.out_dir = None

    @property
    def R(self):
        return self.page.ctx.results

    def on_show(self):
        """Refresh inputs from the run."""

    def compute(self, progress, cancel):
        raise NotImplementedError

    def run(self):
        if self.R is None:
            return
        try:
            fn = self.prepare()
        except ValueError as e:
            self.page.ctx.error("Check the inputs", e)
            return
        self.run_btn.setEnabled(False)
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self.task = Task(fn, name=self.short or self.title)
        self.task.progressed.connect(lambda f, m: (self.bar.setValue(int(1000 * f)), self.bar.setFormat(m[:80])))
        self.task.succeeded.connect(self._ok)
        self.task.failed.connect(self._fail)
        self.task.start()

    def _ok(self, res):
        self.run_btn.setEnabled(True)
        self.bar.setVisible(False)
        self.task = None
        self.show_result(res)
        self.result_card.setVisible(True)

    def _fail(self, msg, tb):
        self.run_btn.setEnabled(True)
        self.bar.setVisible(False)
        self.task = None
        if msg != "Cancelled.":
            self.page.ctx.error(f"{self.title} failed", msg, tb)

    def show_files(self, out_dir, summary_lines):
        self.out_dir = out_dir
        self.text.setPlainText("\n".join(summary_lines))
        while self.thumbs.count():
            w = self.thumbs.takeAt(0).widget()
            if w:
                w.deleteLater()
        for i, f in enumerate(sorted(glob.glob(os.path.join(out_dir, "*.png")))):
            self.thumbs.addWidget(Thumb(f), i // 3, i % 3)

    def open_folder(self):
        if self.out_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.out_dir))

    def point_names(self):
        return self.R.point_names if self.R else []


class ReconPanel(AnalysisPanel):
    short = "3D reconstruction"
    title = "3D reconstruction"
    blurb = ("Each point is triangulated from the frames where both cameras have it (mk04): raw pixels, then Y → −Y and the "
             "output rotation set in step 2. Writes a CSV in mk04's column layout, a MAT file and the trajectory figures.")

    def __init__(self, page):
        super().__init__(page)
        self.tracks = QComboBox()
        self.tracks.addItems(["As exported by the run", "Raw", "Gap-filled"])
        self.form.addRow("Tracks", self.tracks)
        self.frame_lbl = label("", dim=True)
        self.form.addRow("Output frame", self.frame_lbl)
        self.adv.setVisible(False)

    def on_show(self):
        of = self.page.project.output_frame if self.page.project else None
        if of:
            self.frame_lbl.setText(f"Y → −Y {'on' if of.flip_y else 'off'}, rotation {of.rotation_axis} {of.rotation_deg:g}° "
                                   "(change it in step 2 › Advanced)")

    def prepare(self):
        from stereotrack.core.reconstruct import compute_3d, reconstruct_run
        R = self.R
        filled = {0: None, 1: False, 2: True}[self.tracks.currentIndex()]
        of = self.page.project.output_frame if self.page.project else None

        def fn(progress, cancel):
            progress(0.2, "Triangulating…")
            out = reconstruct_run(R, of, filled)
            rec = compute_3d(R, output_frame=of, filled=filled)
            return out, rec
        return fn

    def show_result(self, res):
        out, rec = res
        units = (self.R.calibration or {}).get("units", "mm")
        lines = []
        for n, r in rec.items():
            if len(r["X"]):
                P = np.column_stack([r["X"], r["Y"], r["Z"]])
                ext = np.ptp(P, axis=0)
                lines.append(f"{n:<14} {len(r['X'])} frames   range X {ext[0]:.3f}  Y {ext[1]:.3f}  Z {ext[2]:.3f} {units}")
            else:
                lines.append(f"{n:<14} no frame tracked in both cameras")
        self.headline.setText(f"{len(rec)} point(s) reconstructed.")
        self.show_files(out, lines + ["", "Files: " + ", ".join(os.path.basename(f) for f in glob.glob(os.path.join(out, "*.*")))])


class RigidPanel(AnalysisPanel):
    needs_points = 3
    short = "Rigid body: tilt & volume"
    title = "Rigid body: end-effector tilt and workspace volume"
    blurb = ("Three points on one rigid part (e.g. the delta robot's horns) give a plane: its centroid, normal and tilt "
             "relative to a reference, and the alpha-shape volume of the centroid path (TM_Step3 / mk05).")

    def __init__(self, page):
        super().__init__(page)
        self.p = [QComboBox() for _ in range(3)]
        row = QHBoxLayout()
        for c in self.p:
            row.addWidget(c)
        w = QWidget()
        w.setLayout(row)
        self.form.addRow("Points 1, 2, 3", w)
        self.ref = QComboBox()
        self.ref.addItems(["initial (mean normal of the first frames)", "X axis", "Y axis", "Z axis"])
        self.form.addRow("Tilt reference", self.ref)
        self.videos = QCheckBox("Overlay videos (triangle and normal drawn on both videos; a few minutes)")
        self.form.addRow("", self.videos)
        self.nb = ispin(10, 1, 100000, 1, " frames")
        self.auto_alpha = QCheckBox("Automatic alpha (smallest that encloses every point)")
        self.alpha = dspin(2000, 0.001, 1e9, 10, 3, " mm")
        self.arrow = dspin(5, 0.01, 1e6, 1, 2, " mm")
        self.adv_form.addRow("Frames for 'initial'", self.nb)
        self.adv_form.addRow("", self.auto_alpha)
        self.adv_form.addRow("Alpha radius", self.alpha)
        self.adv_form.addRow("Normal arrow length", self.arrow)
        self.adv_form.addRow(label("The alpha radius changes the volume about tenfold (video4: 520 mm³ at 2000, 52 mm³ "
                                   "automatic). Compare volumes only at the same alpha.", dim=True))
        self.auto_alpha.toggled.connect(lambda on: self.alpha.setEnabled(not on))

    def on_show(self):
        names = self.point_names()
        for i, c in enumerate(self.p):
            cur = c.currentText()
            c.clear()
            c.addItems(names)
            c.setCurrentText(cur if cur in names else (names[i] if i < len(names) else ""))

    def prepare(self):
        from stereotrack.core import rigidbody
        pts = [c.currentText() for c in self.p]
        if len(set(pts)) != 3:
            raise ValueError("Choose three different points.")
        ref = ["initial", "X", "Y", "Z"][self.ref.currentIndex()]
        s = rigidbody.RigidBodySettings(points=pts, reference=ref, baseline_frames=self.nb.value(),
                                        alpha=None if self.auto_alpha.isChecked() else self.alpha.value(),
                                        arrow_length=self.arrow.value(), overlay_videos=self.videos.isChecked(),
                                        output_frame=self.page.project.output_frame if self.page.project else None)
        R = self.R
        return lambda progress, cancel: rigidbody.run(R, s, progress, cancel)

    def show_result(self, res):
        units = (self.R.calibration or {}).get("units", "mm")
        self.headline.setText(f"Average tilt <b>{res.avg_deviation:.3f}°</b>, peak <b>{res.peak_deviation:.3f}°</b> "
                              f"(frame {res.peak_frame}) · workspace volume <b>{res.volume:.6g} {units}³</b> (alpha {res.alpha:.4g})")
        self.headline.setTextFormat(Qt.RichText)
        lines = open(os.path.join(res.out_dir, "VOLandDEV_Summary.txt"), encoding="utf-8").read().splitlines()
        self.show_files(res.out_dir, lines)


class KnownPanel(AnalysisPanel):
    short = "Known-motion check"
    title = "Known-motion check"
    blurb = ("For a point moved by a known distance (e.g. a linear stage moved 10 mm): rest periods are found from the 2D "
             "tracks, each move is the distance between the mean 3D positions of consecutive rests, and it is compared with "
             "the commanded distance. Also reports noise at rest, camera synchronization and path straightness.")

    def __init__(self, page):
        super().__init__(page)
        self.pts = QListWidget()
        self.pts.setMaximumHeight(110)
        self.form.addRow("Points", self.pts)
        self.expected = QLineEdit("10")
        self.expected.setToolTip("One value for every move, or one per move in order (e.g. 10  or  10, 5, 2). Empty = no comparison.")
        self.form.addRow("Commanded distance(s)", self.expected)
        self.rests = QLineEdit()
        self.rests.setPlaceholderText("automatic, or e.g. 0-150, 1850-1997")
        self.form.addRow("Rest frames", self.rests)
        self.smooth = ispin(9, 1, 1001, 2, " frames")
        self.minrest = ispin(30, 5, 100000, 5, " frames")
        self.thr = dspin(0.1, 0.01, 0.99, 0.05, 2, " × peak speed")
        self.calib = QLineEdit()
        self.calib.setPlaceholderText("the run's calibration")
        cb = button("…", slot=self._calib)
        row = QHBoxLayout()
        row.addWidget(self.calib, 1)
        row.addWidget(cb)
        w = QWidget()
        w.setLayout(row)
        self.adv_form.addRow("Motion smoothing", self.smooth)
        self.adv_form.addRow("Minimum rest", self.minrest)
        self.adv_form.addRow("Motion threshold", self.thr)
        self.adv_form.addRow("Other calibration", w)

    def _calib(self):
        f, _ = QFileDialog.getOpenFileName(self, "Calibration", "", "Calibration (*.mat *.json *.yml *.xml)")
        if f:
            self.calib.setText(f)

    def on_show(self):
        sel = {self.pts.item(i).text() for i in range(self.pts.count()) if self.pts.item(i).checkState() == Qt.Checked}
        self.pts.clear()
        for i, n in enumerate(self.point_names()):
            it = QListWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if (n in sel or (not sel and i == 0)) else Qt.Unchecked)
            self.pts.addItem(it)

    def prepare(self):
        from stereotrack.core import knownmotion as km
        from stereotrack.core.calibration import StereoCalibration
        pts = [self.pts.item(i).text() for i in range(self.pts.count()) if self.pts.item(i).checkState() == Qt.Checked]
        if not pts:
            raise ValueError("Tick at least one point.")
        try:
            exp = km.KnownMotionSettings.parse_expected(self.expected.text())
        except ValueError:
            raise ValueError("Commanded distances must be numbers, e.g. 10 or 10, 5, 2.")
        if any(v <= 0 for v in exp):
            raise ValueError("Commanded distances must be positive.")
        rests = km.KnownMotionSettings.parse_ranges(self.rests.text())
        if self.rests.text().strip() and not rests:
            raise ValueError("Rest ranges must look like 0-150, 1850-1997.")
        cal = StereoCalibration.load(self.calib.text()) if self.calib.text().strip() else None
        s = km.KnownMotionSettings(points=pts, expected=exp, rest_ranges=rests, smooth_window=self.smooth.value(),
                                   min_rest=self.minrest.value(), threshold_fraction=self.thr.value(), calibration=cal,
                                   output_frame=self.page.project.output_frame if self.page.project else None)
        R = self.R
        return lambda progress, cancel: km.run(R, s, progress, cancel)

    def show_result(self, res):
        parts = []
        for pt in res["points"]:
            mv = pt.get("moves", [])
            if mv:
                parts.append(f"{pt['name']}: " + ", ".join(f"{m['measured']:.4f}" + (f" ({m['error']:+.4f})" if np.isfinite(m['expected']) else "")
                                                         for m in mv) + f" {res['units']}")
            else:
                parts.append(f"{pt['name']}: no move found")
        self.headline.setText("Measured moves — " + "; ".join(parts))
        self.show_files(res["out_dir"], res["summary"])


class NoisePanel(AnalysisPanel):
    short = "Noise spectrum"
    title = "Noise spectrum"
    blurb = ("The real motion is removed with a moving median and the residual is analysed: RMS noise, the frame-to-frame "
             "(second-difference) noise, and its frequency spectrum (analyzeTrackingNoise). Film something standing still "
             "to measure the noise floor.")
    needs_stereo = False

    def __init__(self, page):
        super().__init__(page)
        self.pt = QComboBox()
        self.cam = QComboBox()
        self.form.addRow("Point", self.pt)
        self.form.addRow("Camera", self.cam)
        self.win = ispin(31, 3, 10001, 2, " frames", "Window of the moving median that estimates the real motion.")
        self.pxmm = dspin(0, 0, 1e6, 1, 3, " px/mm", "0 = report in pixels.")
        self.adv_form.addRow("Trend window", self.win)
        self.adv_form.addRow("Pixels per mm", self.pxmm)

    def on_show(self):
        cur = self.pt.currentText()
        self.pt.clear()
        self.pt.addItems(self.point_names())
        if cur:
            self.pt.setCurrentText(cur)
        self.cam.clear()
        for c in (self.R.cams if self.R else []):
            self.cam.addItem(f"Camera {c.camera}", c.camera)

    def prepare(self):
        from stereotrack.core import noise
        R = self.R
        m = R.point_names.index(self.pt.currentText())
        ci = self.cam.currentIndex()
        c = R.cams[ci]
        win, pxmm = self.win.value(), self.pxmm.value() or None

        def fn(progress, cancel):
            r = noise.analyse(np.arange(c.n_frames), c.X[:, m], c.Y[:, m], c.record_rate_hz, win, pxmm)
            out = os.path.join(R.run_dir, "analyses", "Noise_" + _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
            os.makedirs(out, exist_ok=True)
            name = f"Cam{c.camera}_{R.point_names[m]}"
            noise.save_figure(os.path.join(out, f"Noise_{name}.png"), r, name)
            lines = noise.summary_lines(r, name)
            with open(os.path.join(out, "Noise_Summary.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            return out, r, lines
        return fn

    def show_result(self, res):
        out, r, lines = res
        self.headline.setText(f"RMS noise x {r['xRMS']:.4f}, y {r['yRMS']:.4f} {r['unit']} · frame-to-frame "
                              f"x {r['x2ndDiff']:.4f}, y {r['y2ndDiff']:.4f} {r['unit']}")
        self.show_files(out, lines)


class ComparePanel(AnalysisPanel):
    short = "Compare with another tracker"
    title = "Compare with another tracker"
    blurb = ("Compare one point of this run with another tracker's ProAnalyst-format TXT export (e.g. ProAnalyst Feature "
             "Tracking) on the same videos: constant offset, disagreement after removing it (Bland-Altman), each system's "
             "precision, total displacement start → end window, and 3D with the same calibration for both.")
    needs_stereo = False

    def __init__(self, page):
        super().__init__(page)
        self.pt = QComboBox()
        self.form.addRow("Point of this run", self.pt)
        self.other = QLineEdit("ProAnalyst")
        self.form.addRow("Other tracker's name", self.other)
        self.f1, self.f2 = QLineEdit(), QLineEdit()
        for i, f in enumerate((self.f1, self.f2)):
            row = QHBoxLayout()
            row.addWidget(f, 1)
            row.addWidget(button("…", slot=lambda _=False, f=f, i=i: self._pick(f, i + 1)))
            w = QWidget()
            w.setLayout(row)
            self.form.addRow(f"Other tracker, Cam{i + 1} TXT", w)
            if i == 1:
                self.f2_row = w
        self.expected = dspin(10, 0, 1e6, 1, 4, "", "Commanded displacement in calibration units; 0 = no comparison.")
        self.form.addRow("Commanded displacement", self.expected)
        self.sw = QLineEdit()
        self.sw.setPlaceholderText("first 30 frames")
        self.ew = QLineEdit()
        self.ew.setPlaceholderText("last 30 frames")
        self.jit = ispin(9, 1, 1001, 2, " frames")
        self.lag = ispin(10, 0, 1000, 1, " frames")
        self.op1 = dspin(0, 0, 1e5, 1, 1, " min")
        self.op2 = dspin(0, 0, 1e5, 1, 1, " min")
        self.adv_form.addRow("Start window (still)", self.sw)
        self.adv_form.addRow("End window (still)", self.ew)
        self.adv_form.addRow("Jitter window", self.jit)
        self.adv_form.addRow("Largest lag tested", self.lag)
        self.adv_form.addRow("Operator time, other", self.op1)
        self.adv_form.addRow("Operator time, this", self.op2)

    def _pick(self, field, cam):
        f, _ = QFileDialog.getOpenFileName(self, f"Other tracker's Cam{cam} TXT", os.path.dirname(field.text() or ""), "TXT (*.txt)")
        if f:
            field.setText(f)

    def on_show(self):
        cur = self.pt.currentText()
        self.pt.clear()
        self.pt.addItems(self.point_names())
        if cur:
            self.pt.setCurrentText(cur)
        self.f2_row.setEnabled(self.R is not None and len(self.R.cams) == 2)

    def prepare(self):
        from stereotrack.core import compare as cmp
        from stereotrack.core.knownmotion import KnownMotionSettings
        from stereotrack.core.proanalyst import read_txt
        R = self.R
        m = R.point_names.index(self.pt.currentText())
        files = [self.f1.text().strip()] + ([self.f2.text().strip()] if len(R.cams) == 2 else [])
        if not all(files) or not all(os.path.isfile(f) for f in files):
            raise ValueError("Choose the other tracker's TXT file for each camera.")
        other = [read_txt(f) for f in files]
        this = [cmp.track_from_run(R, m, i) for i in range(len(files))]

        def win(text):
            r = KnownMotionSettings.parse_ranges(text)
            return r[0] if r else None
        s = cmp.CompareSettings(other_name=self.other.text().strip() or "Other", this_name="StereoTrack",
                                expected=self.expected.value() or None, fps=R.cams[0].record_rate_hz,
                                start_window=win(self.sw.text()), end_window=win(self.ew.text()), jitter_window=self.jit.value(),
                                max_lag=self.lag.value(), operator_time_min=(self.op1.value() or None, self.op2.value() or None),
                                calibration=R.calibration_object() if len(files) == 2 else None,
                                output_frame=self.page.project.output_frame if self.page.project else None)
        out = os.path.join(R.run_dir, "analyses", "TrackingComparison_" + _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        return lambda progress, cancel: cmp.compare(other, this, s, out)

    def show_result(self, res):
        cams = res["cams"]
        parts = [f"{c['name']} offset-removed RMS {c['stats']['rmsResidual']:.3f} px" for c in cams]
        if res["threeD"]:
            m = np.linalg.norm(res["threeD"]["displacement"], axis=1)
            parts.append(f"3D displacement {m[0]:.4f} vs {m[1]:.4f}")
        self.headline.setText(" · ".join(parts))
        self.show_files(res["out_dir"], res["summary"])


class AnalyzePage(Page):
    key = "analyze"

    def __init__(self, ctx):
        super().__init__(ctx)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 18, 24, 16)
        lay.setSpacing(10)
        lay.addWidget(PageHeader(7, "Analyze"))
        self.note = label("", dim=True)
        lay.addWidget(self.note)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)
        self.list = QListWidget()
        self.list.setMaximumWidth(280)
        self.list.setMinimumWidth(220)
        self.stack = QStackedWidget()
        self.panels = [ReconPanel(self), RigidPanel(self), KnownPanel(self), NoisePanel(self), ComparePanel(self)]
        for p in self.panels:
            self.list.addItem(p.short or p.title)
            self.stack.addWidget(p)
        self.list.currentRowChanged.connect(self._pick)
        split.addWidget(self.list)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        self.list.setCurrentRow(0)

    def _pick(self, i):
        if 0 <= i < len(self.panels):
            self.stack.setCurrentIndex(i)
            self._update_panel(self.panels[i])

    def _update_panel(self, p):
        R = self.ctx.results
        ok = R is not None and (R.stereo or not p.needs_stereo) and len(R.point_names) >= p.needs_points
        p.form_card.setEnabled(ok)
        p.form_card.setToolTip("" if ok or R is None or len(R.point_names) >= p.needs_points
                               else f"Needs at least {p.needs_points} tracked points.")
        if R is not None:
            p.on_show()

    def on_enter(self):
        R = self.ctx.results
        if R is None:
            self.note.setText("Track the videos first (step 5) or open a run folder.")
        else:
            self.note.setText(f"Analyses run on <b>{os.path.basename(R.run_dir)}</b> and write into its "
                              f"<i>analyses</i> folder." + ("" if R.stereo else
                                                            "  This run has no stereo calibration, so only the 2D analyses "
                                                            "(noise, comparison in 2D) are available."))
            self.note.setTextFormat(Qt.RichText)
        for i, p in enumerate(self.panels):
            it = self.list.item(i)
            it.setForeground(Qt.white if (R is not None and (R.stereo or not p.needs_stereo)) else Qt.gray)
        self._update_panel(self.panels[self.list.currentRow()])

    def status(self):
        R = self.ctx.results
        if R is None:
            return "locked", "Track first"
        d = os.path.join(R.run_dir, "analyses")
        n = len(os.listdir(d)) if os.path.isdir(d) else 0
        return ("done" if n else "todo"), f"{n} analysis output(s)"
