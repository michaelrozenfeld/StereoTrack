"""Step 5: track (TM_Step2_RunAll)."""
from __future__ import annotations

import os
import time

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QMessageBox, QPlainTextEdit,
                               QProgressBar, QScrollArea, QVBoxLayout, QWidget)

from stereotrack.core.pipeline import make_run_dir, run_tracking

from .. import theme
from ..main_window import Page
from ..widgets import Card, Collapsible, button, dspin, ispin, label
from ..workers import Task


class TrackPage(Page):
    key = "track"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.task: Task | None = None
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(28, 22, 28, 22)
        lay.setSpacing(12)
        lay.addWidget(label("5  Track", h1=True))
        lay.addWidget(label("Every frame of every camera is tracked with the settings from step 4; nothing needs attention "
                            "while it runs. Each run goes into a new folder, so earlier results are never overwritten.", dim=True))
        self.summary = Card("What will happen")
        self.sum_lbl = label("")
        self.sum_lbl.setTextFormat(Qt.RichText)
        self.summary.lay.addWidget(self.sum_lbl)
        lay.addWidget(self.summary)
        opt = Card("Options")
        self.videos = QCheckBox("Write a full-length tracking video for each camera (template box and tracked point on "
                                "every frame; adds a few minutes)")
        self.flagged = QCheckBox("Write a video of the flagged frames only (both cameras side by side, with reasons)")
        self.figs = QCheckBox("Save quality-control figures (PNG)")
        for w in (self.videos, self.flagged, self.figs):
            w.toggled.connect(self._store)
            opt.lay.addWidget(w)
        adv = Collapsible("Advanced")
        f = QFormLayout()
        w = QWidget()
        w.setLayout(f)
        self.export = QComboBox()
        self.export.addItems(["Raw", "Gap-filled"])
        self.export.setToolTip("Raw (recommended): frames without a confident match stay NaN.\nGap-filled: gaps up to the "
                               "longest-gap setting are spline-interpolated in the exported TXT; longer gaps stay NaN. Both "
                               "versions are always kept in the results.")
        self.maxgap = ispin(5, 1, 1000, 1, " frames", "Longest gap filled in the gap-filled copy.")
        self.epi = dspin(5, 0.1, 1000, 0.5, 2, " px", "Frames with a larger epipolar distance are flagged (no effect on positions).")
        self.rep = dspin(2, 0.1, 1000, 0.5, 2, " px", "Frames with a larger reprojection error for 3 frames in a row are flagged.")
        self.vq = QComboBox()
        from stereotrack.core.overlays import VIDEO_QUALITY
        for k, v in VIDEO_QUALITY.items():
            self.vq.addItem(v, k)
        self.vq.currentIndexChanged.connect(self._store)
        self.cap = ispin(1500, 10, 10 ** 6, 100, " frames", "Longest flagged-frames video.")
        for wd in (self.maxgap, self.epi, self.rep, self.cap):
            wd.valueChanged.connect(self._store)
        self.export.currentIndexChanged.connect(self._store)
        f.addRow("TXT export", self.export)
        f.addRow("Longest gap filled", self.maxgap)
        f.addRow("Epipolar flag", self.epi)
        f.addRow("Reprojection flag", self.rep)
        f.addRow("Flagged video cap", self.cap)
        f.addRow("Video format", self.vq)
        adv.add(w)
        opt.lay.addWidget(adv)
        lay.addWidget(opt)
        run = Card("Run")
        row = QHBoxLayout()
        self.start_btn = button("▶  Start tracking", primary=True, slot=self.start)
        self.cancel_btn = button("Cancel", danger=True, slot=self.cancel)
        self.cancel_btn.setEnabled(False)
        row.addWidget(self.start_btn)
        row.addWidget(self.cancel_btn)
        row.addStretch(1)
        run.lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        run.lay.addWidget(self.bar)
        self.msg = label("", dim=True)
        run.lay.addWidget(self.msg)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(170)
        run.lay.addWidget(self.log)
        row2 = QHBoxLayout()
        self.open_btn = button("Open run folder", slot=self.open_folder)
        self.open_btn.setEnabled(False)
        self.results_btn = button("See results  →", primary=True, slot=lambda: self.ctx.show_page("results"))
        self.results_btn.setEnabled(False)
        row2.addWidget(self.open_btn)
        row2.addStretch(1)
        row2.addWidget(self.results_btn)
        run.lay.addLayout(row2)
        lay.addWidget(run)
        lay.addStretch(1)
        self._loading = False
        self._run_dir = None

    def on_enter(self):
        p = self.project
        s = p.run_settings
        self._loading = True
        self.videos.setChecked(s.trackingVideos)
        self.flagged.setChecked(s.flaggedVideo)
        self.figs.setChecked(s.qcFigures)
        self.export.setCurrentText(s.exportTracks)
        self.maxgap.setValue(s.maxGap)
        self.epi.setValue(s.epiThresholdPx)
        self.rep.setValue(s.reprojThresholdPx)
        self.cap.setValue(s.flaggedCap)
        self.vq.setCurrentIndex(max(0, self.vq.findData(s.videoQuality)))
        self._loading = False
        self._summary()

    def _store(self, *_):
        if self._loading:
            return
        s = self.project.run_settings
        s.trackingVideos = self.videos.isChecked()
        s.flaggedVideo = self.flagged.isChecked()
        s.qcFigures = self.figs.isChecked()
        s.exportTracks = self.export.currentText()
        s.maxGap = self.maxgap.value()
        s.epiThresholdPx = self.epi.value()
        s.reprojThresholdPx = self.rep.value()
        s.flaggedCap = self.cap.value()
        s.videoQuality = self.vq.currentData() or "compact"
        self.ctx.mark_dirty()
        self._summary()

    def _summary(self):
        p = self.project
        cams = p.active_cameras
        n = max((c.frame_count for c in cams), default=0)
        n_track = (min(n, p.end_frame + 1) if p.end_frame is not None else n) - p.start_frame
        M = len(p.points)
        est = n_track * (0.004 + 0.0045 * M * (2 if p.params.updateMode == "Anchored" else 1)) * 1.15
        if p.run_settings.trackingVideos:
            est += n_track * 0.025 * len(cams)
        problems = []
        if not p.points_complete():
            problems.append("Place every point in every camera (step 3).")
        if any(not c.video or not os.path.isfile(c.video) for c in cams):
            problems.append("A video is missing (step 1).")
        stereo = "yes, with epipolar and reprojection checks" if p.stereo else (
            "no (one camera)" if p.single_camera else "no calibration: 2D only")
        self.sum_lbl.setText(
            f"<table cellspacing=4><tr><td>Cameras</td><td><b>{len(cams)}</b></td></tr>"
            f"<tr><td>Points</td><td><b>{M}</b> ({', '.join(p.point_names)})</td></tr>"
            f"<tr><td>Frames</td><td><b>{max(n_track, 0)}</b> per camera (from frame {p.start_frame})</td></tr>"
            f"<tr><td>Stereo 3D</td><td>{stereo}</td></tr>"
            f"<tr><td>Template update</td><td>{p.params.updateMode}, min NCC {p.params.nccMin:.2f}</td></tr>"
            f"<tr><td>Robust prediction</td><td>{'on' if any(p.params_for(c).robust for c in p.camera_ids) else 'off (MATLAB behaviour)'}</td></tr>"
            f"<tr><td>Output</td><td>{p.runs_dir}\\Run_&lt;date-time&gt;</td></tr>"
            f"<tr><td>Estimated time</td><td>about {max(est / 60, 0.1):.1f} min</td></tr></table>"
            + "".join(f"<p style='color:{theme.WARN}'>⚠ {m}</p>" for m in problems))
        self.start_btn.setEnabled(not problems and self.task is None)

    def start(self):
        p = self.project
        if not p.path:
            if not self.ctx.save_project_as():
                return
        try:
            jobs = p.jobs()
        except ValueError as e:
            QMessageBox.warning(self, "Not ready", str(e))
            return
        self.ctx.save_project()
        s = p.run_settings
        s.frameRange = p.frame_range()
        os.makedirs(p.runs_dir, exist_ok=True)
        run_dir = make_run_dir(p.runs_dir)
        self._run_dir = run_dir
        cal = p.calibration if p.stereo else None
        of = p.output_frame
        self.log.clear()
        self.log.appendPlainText(f"Run folder: {run_dir}")
        scale = p.scale_calibration if p.single_camera else None
        self.task = Task(lambda prog, cancel: run_tracking(jobs, s, run_dir, cal, of, prog, cancel, scale=scale),
                         name="tracking")
        self.task.progressed.connect(self._prog)
        self.task.succeeded.connect(self._done)
        self.task.failed.connect(self._failed)
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.results_btn.setEnabled(False)
        self.open_btn.setEnabled(True)
        self._t0 = time.time()
        self.task.start()

    def _prog(self, f, m):
        self.bar.setValue(int(1000 * f))
        el = time.time() - self._t0
        self.msg.setText(f"{m}      ({el:.0f} s elapsed)")

    def _done(self, R):
        self.task = None
        p = self.project
        p.runs.append(R.run_dir)
        self.ctx.save_project()
        self.ctx.results = R
        self.ctx.results_changed.emit()
        self.bar.setValue(1000)
        self.cancel_btn.setEnabled(False)
        self.results_btn.setEnabled(True)
        self.log.appendPlainText(f"Done in {R.elapsed_s:.0f} s.")
        for w in R.warnings:
            self.log.appendPlainText("warning: " + w)
        self._summary()
        self.ctx.refresh_steps()
        self.ctx.statusBar().showMessage("Tracking complete", 8000)
        self.ctx.show_page("results")

    def _failed(self, msg, tb):
        self.task = None
        self.cancel_btn.setEnabled(False)
        self.results_btn.setEnabled(False)
        self._summary()
        self.log.appendPlainText(("Stopped: " if msg == "Cancelled." else "Error: ") + msg)
        if msg != "Cancelled.":
            self.ctx.error("Tracking failed", msg, tb)
        self._offer_cleanup(msg == "Cancelled.")

    def _offer_cleanup(self, cancelled: bool):
        """An incomplete run folder holds partial files: offer to delete it."""
        d = self._run_dir
        if not d or not os.path.isdir(d):
            return
        what = "cancelled" if cancelled else "stopped by an error"
        r = QMessageBox.question(self, "Incomplete run", f"The run was {what}, so its folder holds incomplete files:\n{d}"
                                 "\n\nDelete the folder?", QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if r == QMessageBox.Yes:
            import shutil
            shutil.rmtree(d, ignore_errors=True)
            self.log.appendPlainText("Incomplete run folder deleted.")
            self.open_btn.setEnabled(False)
            self._run_dir = None
        else:
            self.log.appendPlainText("Incomplete run kept (marked in its status.json; not listed under Results).")

    def cancel(self):
        if self.task is not None:
            self.task.cancel()
            self.msg.setText("Cancelling…")

    def open_folder(self):
        if self._run_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._run_dir))

    def status(self):
        p = self.project
        if not p.points_complete():
            return "locked", "Place the points first"
        if self.ctx.results is not None:
            return "done", f"Last run: {os.path.basename(self.ctx.results.run_dir)}"
        return "todo", "Not tracked yet"

    def shutdown(self):
        if self.task is not None:
            self.task.cancel()
            self.task.wait(3000)
