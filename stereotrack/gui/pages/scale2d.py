"""Step 2 for one camera: 2D scale calibration (two points + a known distance)."""
from __future__ import annotations

import datetime as _dt
import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QMessageBox, QSplitter,
                               QVBoxLayout, QWidget)

from stereotrack.core.discfit import DISC_MIN_NCC, fit_disc
from stereotrack.core.scale import UNITS, ScaleCalibration
from stereotrack.core.video import FrameSource

from .. import theme
from ..widgets import Card, Pill, Timeline, VideoView, button, dspin, label

REMINDER = ("<b>Redo the calibration whenever the camera is moved, bumped, zoomed or refocused, or the resolution changes.</b> "
            "The scale is only valid for motion in the plane where you measured the distance (the same distance from the camera), "
            "roughly square to the camera's view.")


class Scale2DPanel(QWidget):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.src: FrameSource | None = None
        self.pts: list[np.ndarray] = []
        self.calibrating = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 16)
        lay.setSpacing(10)
        lay.addWidget(label("2  Calibration (2D scale)", h1=True))
        lay.addWidget(label("With one camera, calibration is a scale: click two points a known distance apart (for example "
                            "the ends of a ruler, or two marks on the part), enter the real distance, and pixel motion is "
                            "converted to millimetres. Without a calibration, tracks stay in pixels.", dim=True))
        rem = label("⚠ " + REMINDER, rich=True)
        rem.setStyleSheet(f"QLabel {{ background: #3a2a14; border: 1px solid {theme.WARN}; border-radius: 6px; padding: 8px 12px; }}")
        lay.addWidget(rem)
        row = QHBoxLayout()
        self.cal_btn = button("Calibrate now…", primary=True, slot=self.start_calibrating)
        row.addWidget(self.cal_btn)
        row.addWidget(button("Load calibration file…", slot=self.load))
        self.remove_btn = button("Remove (use pixels)", slot=self.remove)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        self.next_btn = button("Next: points  →", primary=True, slot=page.ctx.next_step)
        row.addWidget(self.next_btn)
        lay.addLayout(row)

        self.current = Card("Current calibration")
        self.cur_lbl = label("")
        self.cur_lbl.setTextFormat(Qt.RichText)
        self.current.lay.addWidget(self.cur_lbl)
        self.cur_checks = QVBoxLayout()
        self.current.lay.addLayout(self.cur_checks)
        lay.addWidget(self.current)

        # -- calibrating area ---------------------------------------------------------------
        self.work = QWidget()
        wl = QHBoxLayout(self.work)
        wl.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Horizontal)
        wl.addWidget(split)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.banner = label("")
        self.banner.setTextFormat(Qt.RichText)
        self.banner.setStyleSheet("QLabel { background: #16323d; border: 1px solid #2d6f85; border-radius: 6px; "
                                  "padding: 8px 12px; font-size: 11pt; }")
        ll.addWidget(self.banner)
        self.view = VideoView()
        self.view.setMinimumHeight(380)
        self.view.clicked.connect(self._click)
        ll.addWidget(self.view, 1)
        self.timeline = Timeline(show_problem_buttons=False)
        self.timeline.frame_changed.connect(self._frame)
        ll.addWidget(self.timeline)
        ll.addWidget(label("Use a frame where the reference is clearly visible. Wheel = zoom (zoom in to click precisely), "
                           "right-drag = pan, double-click = fit.", dim=True))
        split.addWidget(left)
        right = QWidget()
        right.setMinimumWidth(320)
        right.setMaximumWidth(400)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        c = Card("Reference distance")
        f = QFormLayout()
        self.dist = dspin(10.0, 0.000001, 1e9, 1.0, 4)
        self.units = QComboBox()
        self.units.addItems(list(UNITS))
        self.dist.valueChanged.connect(self._update)
        self.units.currentTextChanged.connect(self._update)
        dr = QHBoxLayout()
        dr.addWidget(self.dist, 1)
        dr.addWidget(self.units)
        dw = QWidget()
        dw.setLayout(dr)
        f.addRow("Real distance", dw)
        c.lay.addLayout(f)
        self.snap = QCheckBox("Snap clicks to the centre of a dark round marker")
        self.snap.setToolTip("Useful when the two reference points are markers. Uses the marker diameter from step 3.")
        c.lay.addWidget(self.snap)
        self.readout = label("", dim=True)
        self.readout.setTextFormat(Qt.RichText)
        c.lay.addWidget(self.readout)
        r2 = QHBoxLayout()
        r2.addWidget(button("Reset points", slot=self.reset_points))
        r2.addWidget(button("Cancel", slot=self.cancel))
        c.lay.addLayout(r2)
        self.confirm = button("Confirm and save…", primary=True, slot=self.confirm_save)
        c.lay.addWidget(self.confirm)
        rl.addWidget(c)
        rl.addWidget(label("Tips: pick two points as far apart as possible (a 1 px click error matters less over a long "
                           "distance), lying in the plane of the motion, and preferably across the area where the motion "
                           "happens. After both points are placed, clicking again moves the nearer one.", dim=True))
        rl.addStretch(1)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        lay.addWidget(self.work, 1)
        self.stretch = QWidget()
        lay.addWidget(self.stretch, 1)

    @property
    def project(self):
        return self.page.project

    @property
    def ctx(self):
        return self.page.ctx

    # -- state ------------------------------------------------------------------------------
    def refresh(self):
        p = self.project
        cal = p.scale_calibration
        self.work.setVisible(self.calibrating)
        self.stretch.setVisible(not self.calibrating)
        self.current.setVisible(not self.calibrating)
        self.cal_btn.setVisible(not self.calibrating)
        self.remove_btn.setEnabled(cal is not None)
        while self.cur_checks.count():
            w = self.cur_checks.takeAt(0).widget()
            if w:
                w.deleteLater()
        if cal is None:
            self.cur_lbl.setText("No calibration: tracks will be in <b>pixels</b>. Calibrate now, or load a calibration file "
                                 "saved earlier for this camera setup.")
        else:
            made = cal.created.replace("T", " ") if cal.created else "?"
            self.cur_lbl.setText(
                f"<table cellspacing=4>"
                f"<tr><td>Scale</td><td><b>{cal.units_per_px:.6g} {cal.units}/px</b> &nbsp; ({cal.px_per_unit:.4f} px/{cal.units})</td></tr>"
                f"<tr><td>Reference</td><td>{cal.distance:g} {cal.units} over {cal.pixel_distance:.2f} px "
                f"(±1 px click error ≈ ±{cal.click_error_pct:.2f} %)</td></tr>"
                f"<tr><td>Made</td><td>{made} on frame {cal.frame} of {os.path.basename(cal.video) or '?'}</td></tr>"
                f"<tr><td>File</td><td>{cal.source or '(embedded in the project only)'}</td></tr></table>")
            cam = p.cameras[0]
            if cam.width and not cal.matches_video(cam.width, cam.height):
                self.cur_checks.addWidget(Pill(f"This calibration was made on {cal.image_size[1]}×{cal.image_size[0]} images but "
                                               f"the video is {cam.width}×{cam.height}. It does not apply: calibrate again.", "problem"))
            elif cal.video and cam.video and os.path.normcase(cal.video) != os.path.normcase(cam.video):
                self.cur_checks.addWidget(Pill("Made on a different video. Fine if the camera, zoom and focus were not touched "
                                               "between recordings; otherwise calibrate again.", "warning"))
            if cal.click_error_pct > 1:
                self.cur_checks.addWidget(Pill(f"The reference is only {cal.pixel_distance:.0f} px long, so a 1 px click error "
                                               f"changes the scale by {cal.click_error_pct:.1f} %. Use two points further apart.",
                                               "warning"))
        self.next_btn.setEnabled(bool(p.cameras[0].video))

    def _frame_source(self):
        v = self.project.cameras[0].video
        if not v or not os.path.isfile(v):
            return None
        if self.src is None or self.src.path != v:
            if self.src:
                self.src.close()
            self.src = FrameSource(v)
        return self.src

    # -- actions -----------------------------------------------------------------------------
    def start_calibrating(self):
        src = self._frame_source()
        if src is None:
            QMessageBox.information(self, "Calibration", "Load the video in step 1 first.")
            return
        self.calibrating = True
        cal = self.project.scale_calibration
        self.pts = []
        if cal is not None:
            self.dist.setValue(cal.distance)
            self.units.setCurrentText(cal.units)
        n = self.project.cameras[0].frame_count or src.frame_count or 1
        self.timeline.set_range(n)
        self.timeline.set_frame(self.project.start_frame, emit=False)
        self._frame(self.timeline.frame, fit=True)
        self.refresh()
        self._update()

    def cancel(self):
        self.calibrating = False
        self.pts = []
        self.refresh()

    def reset_points(self):
        self.pts = []
        self._update()

    def _frame(self, k, fit=False):
        src = self._frame_source()
        if src is None:
            return
        self.view.set_frame(src.get(k), fit=fit)
        self._update()

    def _click(self, x, y):
        if not self.calibrating:
            return
        p = np.array([x, y])
        if self.snap.isChecked():
            img = self._frame_source().get(self.timeline.frame)
            D = self.project.marker_diameter_px
            xy, _, score = fit_disc(img, p, D)
            if score >= DISC_MIN_NCC:
                p = xy
            else:
                self.ctx.statusBar().showMessage("No dark round marker near the click; the click itself is used.", 5000)
        if len(self.pts) < 2:
            self.pts.append(p)
        else:
            i = int(np.argmin([np.hypot(*(q - p)) for q in self.pts]))
            self.pts[i] = p
        self._update()

    def _update(self):
        v = self.view
        v.clear_overlay()
        n = len(self.pts)
        for i, q in enumerate(self.pts):
            v.add_marker(q[0], q[1], theme.ACCENT, "+", 22, 2)
            v.add_circle(q[0], q[1], 6, theme.ACCENT, 1.5)
            v.add_text(q[0] + 10, q[1] - 10, f"P{i + 1}", theme.ACCENT)
        if n == 2:
            a, b = self.pts
            v.add_line([a[0], b[0]], [a[1], b[1]], "#ffd166", 1.5, Qt.DashLine)
            d = float(np.hypot(*(b - a)))
            u = self.units.currentText()
            v.add_text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, f"{self.dist.value():g} {u}  ({d:.1f} px)", "#ffd166")
            k = self.dist.value() / d if d > 0 else float("nan")
            self.readout.setText(f"Pixel distance <b>{d:.2f} px</b><br>Scale <b>{k:.6g} {u}/px</b> ({1 / k:.4f} px/{u})<br>"
                                 f"±1 px click error ≈ ±{100 / d:.2f} % of the scale")
            self.banner.setText("Both points placed. Enter the real distance, check the line, then <b>Confirm and save</b>. "
                                "Click again near a point to move it.")
        else:
            self.readout.setText("")
            self.banner.setText(f"Click <b>point {n + 1}</b> of 2 on the reference (zoom in for precision).")
        self.confirm.setEnabled(n == 2)

    def confirm_save(self):
        if len(self.pts) != 2:
            return
        d = float(np.hypot(*(self.pts[1] - self.pts[0])))
        if d < 5:
            QMessageBox.warning(self, "Calibration", "The two points are almost on top of each other. Pick two points further apart.")
            return
        if d < 50 and QMessageBox.question(
                self, "Short reference", f"The reference is only {d:.0f} px long: a 1 px click error changes the scale by "
                f"{100 / d:.1f} %. Use it anyway?") != QMessageBox.Yes:
            return
        cam = self.project.cameras[0]
        cal = ScaleCalibration(p1=[float(v) for v in self.pts[0]], p2=[float(v) for v in self.pts[1]],
                               distance=self.dist.value(), units=self.units.currentText(),
                               image_size=(cam.height, cam.width) if cam.width else None, video=cam.video,
                               frame=self.timeline.frame)
        base = self.project.folder or os.path.dirname(cam.video)
        default = os.path.join(base, f"scale_calibration_{_dt.datetime.now():%Y-%m-%d}.json")
        f, _ = QFileDialog.getSaveFileName(self, "Save the 2D calibration for future use", default,
                                           "2D scale calibration (*.json)")
        if f:
            try:
                cal.save(f)
            except OSError as e:
                self.ctx.error("Could not save the calibration file", e)
        elif QMessageBox.question(self, "Not saved to a file", "Use the calibration in this project without saving a file "
                                  "for future use?") != QMessageBox.Yes:
            return
        self.project.scale_calibration = cal
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.calibrating = False
        self.pts = []
        self.refresh()
        self.ctx.refresh_steps()

    def load(self):
        start = (self.project.scale_calibration.source if self.project.scale_calibration else "") or self.project.folder
        f, _ = QFileDialog.getOpenFileName(self, "2D scale calibration", os.path.dirname(start) if start else "",
                                           "2D scale calibration (*.json);;All files (*)")
        if not f:
            return
        try:
            cal = ScaleCalibration.load(f)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not read the calibration", e)
            return
        self.project.scale_calibration = cal
        self.calibrating = False
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.refresh()
        self.ctx.refresh_steps()

    def remove(self):
        self.project.scale_calibration = None
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.refresh()
        self.ctx.refresh_steps()

    def shutdown(self):
        if self.src:
            self.src.close()
            self.src = None
