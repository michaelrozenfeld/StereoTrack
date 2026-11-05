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
from ..widgets import Card, Collapsible, ElidedLabel, PageHeader, StatTile, banner, button, dspin, ispin, label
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
        lay.setContentsMargins(36, 28, 36, 28)
        lay.setSpacing(16)
        lay.addWidget(PageHeader(5, "Track", "Every frame of every camera is tracked with the settings from step 4; nothing "
                                 "needs attention while it runs. Each run goes into a new folder, so earlier results are "
                                 "never overwritten."))
        self.summary = Card("What will happen", icon="run")
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.t_cams, self.t_pts, self.t_frames, self.t_time = (StatTile("Cameras"), StatTile("Points"),
                                                               StatTile("Frames per camera"), StatTile("Estimated time"))
        for t in (self.t_cams, self.t_pts, self.t_frames, self.t_time):
            tiles.addWidget(t, 1)
        self.summary.lay.addLayout(tiles)
        self.sum_lbl = label("")
        self.sum_lbl.setTextFormat(Qt.RichText)
        self.summary.lay.addWidget(self.sum_lbl)
        self.problems = banner("", "warn")
        self.problems.setVisible(False)
        self.summary.lay.addWidget(self.problems)
        lay.addWidget(self.summary)
        opt = Card("Outputs", icon="film", subtitle="Tracks, exports and the summary are always written.")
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
        run = Card("Run", icon="target")
        row = QHBoxLayout()
        row.setSpacing(8)
        self.start_btn = button("Start tracking", primary=True, big=True, icon="play", slot=self.start)
        self.cancel_btn = button("Cancel", danger=True, big=True, icon="stop", slot=self.cancel)
        self.cancel_btn.setEnabled(False)
        row.addWidget(self.start_btn)
        row.addWidget(self.cancel_btn)
        row.addStretch(1)
        self.open_btn = button("Open run folder", icon="folder", slot=self.open_folder)
        self.open_btn.setEnabled(False)
        self.results_btn = button("See results", primary=True, icon="arrow_right", slot=lambda: self.ctx.show_page("results"))
        self.results_btn.setEnabled(False)
        row.addWidget(self.open_btn)
        row.addWidget(self.results_btn)
        run.lay.addLayout(row)
        brow = QHBoxLayout()
        brow.addWidget(label("Many videos of the same setup? Track them all with these points and settings:", dim=True))
        self.batch_btn = button("Batch tracking…", icon="film", slot=self.ctx.batch_tracking,
                                tooltip="Find this project's points in each new video automatically, then track every video.")
        brow.addWidget(self.batch_btn)
        brow.addStretch(1)
        run.lay.addLayout(brow)
        prow = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.pct = label("", dim=True, wrap=False)
        self.pct.setMinimumWidth(44)
        self.pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        prow.addWidget(self.bar, 1)
        prow.addWidget(self.pct)
        run.lay.addLayout(prow)
        self.msg = ElidedLabel("Ready when you are.", dim=True)
        run.lay.addWidget(self.msg)
        self.log_box = Collapsible("Log", expanded=False)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(140)
        self.log.setMaximumHeight(220)
        self.log.setProperty("mono", True)
        self.log.setStyleSheet('font-family: "Cascadia Mono", Consolas, monospace; font-size: 9pt;')
        self.log_box.add(self.log)
        run.lay.addWidget(self.log_box)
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
        problems += p.border_problems()
        stereo = "yes, with epipolar and reprojection checks" if p.stereo else (
            "no (one camera)" if p.single_camera else "no calibration: 2D only")
        self.t_cams.set(str(len(cams)), "stereo 3D" if p.stereo else "2D")
        self.t_pts.set(str(M), ", ".join(p.point_names))
        self.t_frames.set(f"{max(n_track, 0):,}", f"from frame {p.start_frame}")
        self.t_time.set(f"~{max(est / 60, 0.1):.1f} min", "with the chosen outputs")
        dim = theme.FG_DIM
        rows = [("Stereo 3D", stereo), ("Template update", f"{p.params.updateMode}, min NCC {p.params.nccMin:.2f}"),
                ("Robust tracking", "on" if any(p.params_for(c).robust for c in p.camera_ids) else "off (MATLAB behaviour)"),
                ("Output", os.path.join(p.runs_dir, "Run_&lt;date-time&gt;"))]
        self.sum_lbl.setText("<table cellspacing=0 cellpadding=3>" + "".join(
            f"<tr><td style='color:{dim}; padding-right:18px'>{k}</td><td>{v}</td></tr>" for k, v in rows) + "</table>")
        self.problems.setVisible(bool(problems))
        self.problems.setText("<br>".join(problems))
        self.start_btn.setEnabled(not problems and self.task is None)
        self.batch_btn.setEnabled(not problems and self.task is None)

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
        self.log_box.btn.setChecked(True)
        self.log_box._toggle(True)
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
        self.pct.setText(f"{100 * f:.0f} %")
        el = time.time() - self._t0
        eta = f" · about {el * (1 - f) / f / 60:.1f} min left" if f > 0.03 else ""
        self.msg.setText(f"{m}  ·  {el:.0f} s elapsed{eta}")

    def _done(self, R):
        self.task = None
        p = self.project
        p.runs.append(R.run_dir)
        self.ctx.save_project()
        self.ctx.results = R
        self.ctx.results_changed.emit()
        self.bar.setValue(1000)
        self.pct.setText("100 %")
        self.msg.setText(f"Done in {R.elapsed_s:.0f} s.")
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
