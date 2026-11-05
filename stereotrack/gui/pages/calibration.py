"""Step 2: stereo calibration."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QScrollArea, QStackedWidget,
                               QVBoxLayout, QWidget)

from stereotrack.core.calibration import StereoCalibration

from .. import theme
from ..main_window import Page
from ..widgets import Card, Collapsible, PageHeader, Pill, banner, button, dspin, label


class CalibrationPage(Page):
    key = "calibration"

    def __init__(self, ctx):
        super().__init__(ctx)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        from .scale2d import Scale2DPanel
        self.stack = QStackedWidget()
        self.stack.addWidget(scroll)                 # two cameras: stereo calibration
        self.scale2d = Scale2DPanel(self)            # one camera: 2D scale
        self.stack.addWidget(self.scale2d)
        outer.addWidget(self.stack)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(36, 28, 36, 28)
        lay.setSpacing(16)
        lay.addWidget(PageHeader(2, "Calibration"))
        self.intro = label("", dim=True)
        lay.addWidget(self.intro)
        card = Card("Stereo calibration")
        row = QHBoxLayout()
        row.addWidget(button("Load calibration file…", primary=True, slot=self.load,
                             tooltip="MATLAB .mat with a stereoParameters variable, a StereoTrack .json, or an OpenCV .yml/.xml"))
        row.addWidget(button("Calibrate from checkerboard images…", slot=self.ctx.calibration_wizard))
        self.save_btn = button("Save as JSON…", slot=self.save_json)
        self.remove_btn = button("Remove", slot=self.remove)
        row.addWidget(self.save_btn)
        row.addWidget(self.remove_btn)
        row.addStretch(1)
        card.lay.addLayout(row)
        self.summary = label("")
        card.lay.addWidget(self.summary)
        self.checks = QVBoxLayout()
        card.lay.addLayout(self.checks)
        lay.addWidget(card)
        self.epi_card = Card("Quick check with your points")
        self.epi_text = label("", dim=True)
        self.epi_card.lay.addWidget(self.epi_text)
        self.epi_pills = QVBoxLayout()
        self.epi_card.lay.addLayout(self.epi_pills)
        lay.addWidget(self.epi_card)
        adv = Collapsible("Advanced: 3D output coordinate frame")
        adv.add(label("Reconstructed points are in Camera 1's coordinate frame, then (as mk04) Y is flipped and an output "
                      "rotation is applied, so the axes point in convenient directions. Distances and angles do not depend "
                      "on this; only the naming of X, Y and Z does. The lab default is Y → −Y, then −90° about X.", dim=True))
        f = QFormLayout()
        w = QWidget()
        w.setLayout(f)
        self.flip = QCheckBox("Flip Y (Y → −Y)")
        self.axis = QComboBox()
        self.axis.addItems(["none", "X", "Y", "Z"])
        self.deg = dspin(-90, -360, 360, 15, 1, "°")
        for wd in (self.flip,):
            wd.toggled.connect(self._frame)
        self.axis.currentTextChanged.connect(self._frame)
        self.deg.valueChanged.connect(self._frame)
        f.addRow("", self.flip)
        f.addRow("Rotation axis", self.axis)
        f.addRow("Rotation angle", self.deg)
        adv.add(w)
        lay.addWidget(adv)
        nav = QHBoxLayout()
        nav.addStretch(1)
        nav.addWidget(button("Next: points  →", primary=True, slot=ctx.next_step))
        lay.addLayout(nav)
        lay.addStretch(1)
        self._loading = False

    def load(self):
        start = (self.project.calibration.source if self.project.calibration else "") or self.project.folder
        f, _ = QFileDialog.getOpenFileName(self, "Stereo calibration", os.path.dirname(start) if start else "",
                                           "Calibration (*.mat *.json *.yml *.yaml *.xml);;All files (*)")
        if not f:
            return
        try:
            cal = StereoCalibration.load(f)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not read the calibration", e)
            return
        self.project.calibration = cal
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.refresh()

    def save_json(self):
        cal = self.project.calibration
        if cal is None:
            return
        base = os.path.splitext(cal.source)[0] if cal.source else os.path.join(self.project.folder, "calibration")
        f, _ = QFileDialog.getSaveFileName(self, "Save calibration", base + ".json", "JSON (*.json)")
        if f:
            cal.source = f
            cal.save_json(f)
            self.ctx.mark_dirty()
            self.refresh()

    def remove(self):
        self.project.calibration = None
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.refresh()

    def _frame(self):
        if self._loading:
            return
        of = self.project.output_frame
        of.flip_y = self.flip.isChecked()
        of.rotation_axis = self.axis.currentText().upper() if self.axis.currentText() != "none" else "NONE"
        of.rotation_deg = self.deg.value()
        self.ctx.mark_dirty()

    def on_enter(self):
        self.refresh()

    def refresh(self):
        p = self.project
        self.stack.setCurrentIndex(1 if p.single_camera else 0)
        if p.single_camera:
            self.scale2d.refresh()
            self.ctx.refresh_steps()
            return
        self._loading = True
        of = p.output_frame
        self.flip.setChecked(of.flip_y)
        self.axis.setCurrentText(of.rotation_axis if of.rotation_axis in ("X", "Y", "Z") else "none")
        self.deg.setValue(of.rotation_deg)
        self._loading = False
        if p.single_camera:
            self.intro.setText("One camera: no calibration is needed. Tracks are in pixels. (Load a calibration only if you "
                               "switch to two cameras.)")
        else:
            self.intro.setText("The stereo calibration turns the two cameras' pixel positions into millimetres and checks "
                               "that both cameras track the same physical point. Without one you still get both 2D tracks.")
        while self.checks.count():
            w = self.checks.takeAt(0).widget()
            if w:
                w.deleteLater()
        cal = p.calibration
        self.save_btn.setEnabled(cal is not None)
        self.remove_btn.setEnabled(cal is not None)
        if cal is None:
            self.summary.setText("No calibration loaded.")
        else:
            c1, c2 = cal.cam1, cal.cam2
            rep = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.3f} px"  # noqa: E731
            sz = lambda c: f"{c.image_size[1]}×{c.image_size[0]}" if c.image_size else "?"  # noqa: E731
            self.summary.setText(
                f"<table cellspacing=4>"
                f"<tr><td>Source</td><td><b>{os.path.basename(cal.source) or '(embedded)'}</b> "
                f"<span style='color:{theme.FG_DIM}'>{os.path.dirname(cal.source)}</span></td></tr>"
                f"<tr><td>Units</td><td>{cal.units}</td></tr>"
                f"<tr><td>Baseline</td><td>{cal.baseline:.2f} {cal.units}</td></tr>"
                f"<tr><td>Focal length</td><td>Cam1 {c1.K[0, 0]:.1f} px, Cam2 {c2.K[0, 0]:.1f} px</td></tr>"
                f"<tr><td>Image size</td><td>Cam1 {sz(c1)}, Cam2 {sz(c2)}</td></tr>"
                f"<tr><td>Calibration reprojection error</td><td>Cam1 {rep(c1.mean_reprojection_error)}, "
                f"Cam2 {rep(c2.mean_reprojection_error)}</td></tr>"
                f"<tr><td>Lens distortion</td><td>Cam1 k = {np.round(c1.radial, 4).tolist()}, Cam2 k = {np.round(c2.radial, 4).tolist()}</td></tr>"
                f"</table>")
            for i, (c, cs) in enumerate(((c1, p.cameras[0]), (c2, p.cameras[1]))):
                if c.image_size and cs.width and (c.image_size[1], c.image_size[0]) != (cs.width, cs.height):
                    self.checks.addWidget(Pill(f"Camera {i + 1}: the calibration is for {c.image_size[1]}×{c.image_size[0]} "
                                               f"images but the video is {cs.width}×{cs.height}. It cannot be used.", "problem"))
        self._epi_check()
        self.ctx.refresh_steps()

    def _epi_check(self):
        while self.epi_pills.count():
            w = self.epi_pills.takeAt(0).widget()
            if w:
                w.deleteLater()
        p = self.project
        cal = p.calibration
        self.epi_card.setVisible(not p.single_camera)
        if cal is None:
            self.epi_text.setText("Load a calibration to check it against the points.")
            return
        pts = [(pt.name, pt.cam(1).xy, pt.cam(2).xy) for pt in p.points if pt.cam(1).placed and pt.cam(2).placed]
        if not pts:
            self.epi_text.setText("Once points are placed in both cameras (step 3), their epipolar distance on the start frame "
                                  "is shown here: under about 2 px means the calibration matches these videos.")
            return
        self.epi_text.setText("Epipolar distance of each point on the start frame (how far Camera 2's point is from the line "
                              "Camera 1's point predicts). A few pixels is normal; tens of pixels means the calibration does "
                              "not match these cameras (moved, refocused or another rig) or the point order differs.")
        for name, a, b in pts:
            d = float(cal.epipolar_distance(np.atleast_2d(a), np.atleast_2d(b))[0])
            lvl = "ok" if d <= 2 else ("warning" if d <= 10 else "problem")
            self.epi_pills.addWidget(Pill(f"{name}: {d:.2f} px", lvl))

    def status(self):
        p = self.project
        if p.single_camera:
            sc = p.scale_calibration
            if sc is None:
                return "todo", "Optional 2D scale: tracks stay in pixels"
            cam = p.cameras[0]
            if cam.width and not sc.matches_video(cam.width, cam.height):
                return "warn", "The 2D scale was made for another image size"
            return "done", f"2D scale {sc.units_per_px:.5g} {sc.units}/px"
        if p.calibration is None:
            return "todo", "No calibration: 2D only"
        return "done", os.path.basename(p.calibration.source) or "loaded"

    def on_leave(self):
        if self.scale2d.calibrating:
            self.scale2d.cancel()

    def shutdown(self):
        self.scale2d.shutdown()
