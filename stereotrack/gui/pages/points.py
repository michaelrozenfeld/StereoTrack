"""Step 3: points. Click each point in each camera; markers snap to their
centre (disc fit), anything else can be tracked as a natural feature; the
second camera shows the epipolar line and offers to move a point onto it
(TM_Step1_Setup's labelPoints)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QInputDialog,
                               QListWidget, QListWidgetItem, QMessageBox, QSplitter, QTabBar, QVBoxLayout, QWidget)

from stereotrack.core.discfit import DISC_MIN_NCC, fit_disc
from stereotrack.core.project import PointCam, validate_point_name
from stereotrack.core.tracker import round_half_away
from stereotrack.core.video import FrameSource

from .. import theme
from ..main_window import Page
from ..widgets import Card, Collapsible, PageHeader, VideoView, banner, button, dspin, ispin, label, set_banner


def _dot(color: str) -> QPixmap:
    pm = QPixmap(12, 12)
    pm.fill(QColor(color))
    return pm


class FeatureDialog(QDialog):
    def __init__(self, parent, name, score, default=41):
        super().__init__(parent)
        self.setWindowTitle("Point type")
        lay = QVBoxLayout(self)
        lay.addWidget(label(f"No dark circular marker near the click for <b>{name}</b> (best disc match NCC {score:.2f}).<br><br>"
                            "Track the clicked spot as a <b>natural feature</b> (a corner, a bolt head, an edge intersection)? "
                            "The template must be large enough to hold the distinctive detail.", rich=True))
        f = QFormLayout()
        self.size = ispin(default, 7, 501, 2, " px", "Template size (odd)")
        f.addRow("Template size", self.size)
        lay.addLayout(f)
        bb = QDialogButtonBox()
        self.feat = bb.addButton("Track as natural feature", QDialogButtonBox.AcceptRole)
        bb.addButton("Click again", QDialogButtonBox.RejectRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def template_px(self) -> int:
        s = self.size.value()
        return 2 * (s // 2) + 1


class PointsPage(Page):
    key = "points"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.sources: dict[int, FrameSource] = {}
        self.frames: dict[int, np.ndarray] = {}
        self.cam = 1
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        top.addWidget(PageHeader(3, "Points"))
        self.tabs = QTabBar()
        self.tabs.addTab("Camera 1")
        self.tabs.addTab("Camera 2")
        self.tabs.currentChanged.connect(self._tab)
        top.addSpacing(20)
        top.addWidget(self.tabs)
        top.addStretch(1)
        top.addWidget(button("Fit view (F)", slot=lambda: self.view.fit()))
        ll.addLayout(top)
        self.banner = banner("", "info")
        self.banner.setStyleSheet(self.banner.styleSheet().replace("padding: 9px 12px;", "padding: 10px 14px; font-size: 10.5pt;"))
        ll.addWidget(self.banner)
        self.view = VideoView()
        self.view.clicked.connect(self._click)
        self.view.hovered.connect(self._hover)
        ll.addWidget(self.view, 1)
        self.hint = label("Wheel = zoom · right-drag = pan · double-click = fit. The dashed ring shows the marker size you "
                          "entered; it should roughly match the marker.", dim=True)
        ll.addWidget(self.hint)
        split.addWidget(left)

        right = QWidget()
        right.setMinimumWidth(330)
        right.setMaximumWidth(420)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        c = Card("Points")
        c.lay.addWidget(label("Names and order are the same in both cameras. Click a point in the list to (re)place it.", dim=True))
        self.list = QListWidget()
        self.list.setMinimumHeight(170)
        self.list.currentRowChanged.connect(lambda _: self.redraw())
        c.lay.addWidget(self.list)
        r1 = QHBoxLayout()
        r1.addWidget(button("Add", icon="plus", slot=self.add_point))
        r1.addWidget(button("Rename", slot=self.rename))
        r1.addWidget(button("Remove", slot=self.remove))
        c.lay.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(button("", icon="up", tooltip="Move up", slot=lambda: self.move(-1)))
        r2.addWidget(button("", icon="down", tooltip="Move down", slot=lambda: self.move(1)))
        r2.addWidget(button("Clear in this camera", slot=self.clear_here))
        c.lay.addLayout(r2)
        rl.addWidget(c)
        c2 = Card("Marker")
        f = QFormLayout()
        self.diam = dspin(45, 4, 2000, 1, 1, " px", "Rough diameter of a marker on the first frame. Each marker's exact size "
                          "is then measured when you click it (0.8–1.2 × this value).")
        self.diam.valueChanged.connect(self._diam)
        f.addRow("Approx. diameter", self.diam)
        c2.lay.addLayout(f)
        self.auto_adv = QCheckBox("After a click, select the next point")
        self.auto_adv.setChecked(True)
        c2.lay.addWidget(self.auto_adv)
        self.info = label("", dim=True)
        c2.lay.addWidget(self.info)
        adv = Collapsible("Advanced")
        f2 = QFormLayout()
        w = QWidget()
        w.setLayout(f2)
        self.min_ncc = dspin(DISC_MIN_NCC, 0.1, 0.99, 0.05, 2, "", "Disc fit score needed to treat a click as a marker.")
        self.snap = dspin(0.25, 0.05, 1.0, 0.05, 2, " × D", "How far from the click the marker centre may be.")
        self.light = QCheckBox("Light markers on a dark background")
        self.feat_size = ispin(41, 7, 501, 2, " px", "Default template size for natural features.")
        self.show_tpl = QCheckBox("Show template and search window")
        self.show_tpl.setChecked(True)
        self.show_tpl.toggled.connect(lambda _: self.redraw())
        f2.addRow("Marker score ≥", self.min_ncc)
        f2.addRow("Snap radius", self.snap)
        f2.addRow("", self.light)
        f2.addRow("Feature template", self.feat_size)
        f2.addRow("", self.show_tpl)
        adv.add(w)
        c2.lay.addWidget(adv)
        rl.addWidget(c2)
        rl.addStretch(1)
        self.next_btn = button("Next: preview && tune  →", primary=True, slot=ctx.next_step)
        rl.addWidget(self.next_btn)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        self._hover_ring = []
        QShortcut(QKeySequence("F"), self, activated=self.view.fit)
        ctx.project_changed.connect(self._invalidate)

    # -- data -----------------------------------------------------------------------------
    def _invalidate(self):
        for s in self.sources.values():
            s.close()
        self.sources, self.frames = {}, {}

    def frame(self, cam):
        if cam not in self.frames:
            c = self.project.cameras[cam - 1]
            if not c.video:
                return None
            try:
                if cam not in self.sources:
                    self.sources[cam] = FrameSource(c.video)
                self.frames[cam] = self.sources[cam].get(self.project.start_frame)
            except Exception as e:  # noqa: BLE001
                self.ctx.statusBar().showMessage(f"Cannot read Camera {cam}: {e}", 6000)
                return None
        return self.frames[cam]

    def on_enter(self):
        p = self.project
        self.tabs.setTabVisible(1, not p.single_camera)
        if p.single_camera:
            self.cam = 1
        self.diam.blockSignals(True)
        self.diam.setValue(p.marker_diameter_px)
        self.diam.blockSignals(False)
        if not p.points:
            p.add_point("point1")
            self.ctx.mark_dirty()
        self.fill_list()
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.cam - 1)
        self.tabs.blockSignals(False)
        self.view.set_frame(self.frame(self.cam), fit=True)
        self._select_next_unplaced()
        self.redraw()

    def fill_list(self):
        row = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for pt in self.project.points:
            marks = []
            for c in self.project.camera_ids:
                pc = pt.cam(c)
                marks.append(f"Cam{c} {'✓' if pc.placed else '·'}")
            pc = pt.cam(self.cam)
            kind = ""
            if pc.placed:
                kind = f"marker {pc.size_px:.0f} px" if pc.type == "marker" else f"feature {pc.feature_template_px} px"
            it = QListWidgetItem(f"{pt.name}    {'   '.join(marks)}    {kind}")
            it.setIcon(_dot(pt.color))
            self.list.addItem(it)
        self.list.blockSignals(False)
        if self.project.points:
            self.list.setCurrentRow(min(max(row, 0), len(self.project.points) - 1))

    def _select_next_unplaced(self):
        pts = self.project.points
        for i, pt in enumerate(pts):
            if not pt.cam(self.cam).placed:
                self.list.setCurrentRow(i)
                return True
        return False

    @property
    def current(self):
        i = self.list.currentRow()
        return self.project.points[i] if 0 <= i < len(self.project.points) else None

    # -- actions ----------------------------------------------------------------------------
    def _tab(self, i):
        self.cam = i + 1
        self.view.set_frame(self.frame(self.cam), fit=True)
        self.fill_list()
        self._select_next_unplaced()
        self.redraw()

    def _diam(self, v):
        self.project.marker_diameter_px = float(v)
        self.ctx.mark_dirty()
        self.redraw()

    def add_point(self):
        p = self.project
        name, ok = QInputDialog.getText(self, "Add point", "Name (letters, digits, underscores):",
                                        text=f"point{len(p.points) + 1}")
        if not ok:
            return
        msg = validate_point_name(name.strip(), p.point_names)
        if msg:
            QMessageBox.warning(self, "Name", msg)
            return
        p.add_point(name.strip())
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.fill_list()
        self.list.setCurrentRow(len(p.points) - 1)

    def rename(self):
        pt = self.current
        if pt is None:
            return
        name, ok = QInputDialog.getText(self, "Rename point", "New name:", text=pt.name)
        if not ok or name.strip() == pt.name:
            return
        msg = validate_point_name(name.strip(), [n for n in self.project.point_names if n != pt.name])
        if msg:
            QMessageBox.warning(self, "Name", msg)
            return
        pt.name = name.strip()
        self.ctx.mark_dirty()
        self.fill_list()
        self.redraw()

    def remove(self):
        pt = self.current
        if pt is None:
            return
        if QMessageBox.question(self, "Remove point", f"Remove {pt.name} from both cameras?") != QMessageBox.Yes:
            return
        self.project.points.remove(pt)
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.fill_list()
        self.redraw()

    def move(self, d):
        i = self.list.currentRow()
        pts = self.project.points
        j = i + d
        if 0 <= i < len(pts) and 0 <= j < len(pts):
            pts[i], pts[j] = pts[j], pts[i]
            self.ctx.mark_dirty()
            self.fill_list()
            self.list.setCurrentRow(j)

    def clear_here(self):
        pt = self.current
        if pt is not None:
            pt.cams[self.cam] = PointCam()
            self.ctx.mark_dirty()
            self.fill_list()
            self.redraw()

    def _click(self, x, y):
        pt = self.current
        frame = self.frame(self.cam)
        if pt is None or frame is None:
            return
        D = self.diam.value()
        click = np.array([x, y])
        self.ctx.statusBar().showMessage("Fitting…")
        xy, d, score = fit_disc(frame, click, D, snap_radius=max(3.0, self.snap.value() * D), invert=self.light.isChecked())
        self.ctx.statusBar().clearMessage()
        typ, feat = "marker", None
        if score < self.min_ncc.value():
            dlg = FeatureDialog(self, pt.name, score, self.feat_size.value())
            if dlg.exec() != QDialog.Accepted:
                return
            feat = dlg.template_px()
            typ, xy, d = "feature", click, feat / 2   # treated as a marker of half the template size
        others = [q.cam(self.cam) for q in self.project.points if q is not pt and q.cam(self.cam).placed]
        if any(np.hypot(*(np.array(o.xy) - xy)) < 0.5 * d for o in others):
            QMessageBox.warning(self, "Already labelled", "That point is already labelled. Click the next point.")
            return
        d_before = d_after = None
        cal = self.project.calibration
        other_cam = 3 - self.cam
        other = pt.cam(other_cam) if not self.project.single_camera else None
        if cal is not None and other is not None and other.placed:
            dist, xy_on, _ = cal.epipolar_check(other.xy, other_cam, frame.shape[:2], xy)
            d_before = d_after = dist
            if dist > 2 and np.hypot(*(xy_on - xy)) <= 0.2 * d:
                box = QMessageBox(self)
                box.setWindowTitle("Stereo correspondence")
                box.setText(f"<b>{pt.name}</b> is {dist:.1f} px from the epipolar line of {pt.name} in Camera {other_cam}, so the "
                            f"two cameras would track slightly different spots (correct matches are within about 1 px on a still frame)."
                            f"<br><br><b>Move onto the line</b>: shift the point {np.hypot(*(xy_on - xy)):.1f} px, the smallest move "
                            f"that makes both cameras agree.<br><b>Keep</b>: if the Camera {other_cam} point is the one that is off, "
                            f"place it again there instead.")
                mv = box.addButton("Move onto the line", QMessageBox.AcceptRole)
                keep = box.addButton("Keep", QMessageBox.DestructiveRole)
                again = box.addButton("Click again", QMessageBox.RejectRole)
                box.setDefaultButton(mv)
                box.exec()
                if box.clickedButton() is again:
                    return
                if box.clickedButton() is mv:
                    xy = xy_on
                    if other_cam == 1:
                        d_after = float(cal.epipolar_distance(np.atleast_2d(other.xy), np.atleast_2d(xy))[0])
                    else:
                        d_after = float(cal.epipolar_distance(np.atleast_2d(xy), np.atleast_2d(other.xy))[0])
                del keep
            elif dist > 2:
                box = QMessageBox(self)
                box.setIcon(QMessageBox.Warning)
                box.setWindowTitle("Stereo correspondence")
                box.setText(f"<b>{pt.name}</b> is {dist:.1f} px from the epipolar line of {pt.name} in Camera {other_cam}: far more "
                            f"than the same point seen from two angles. Likely causes:<ul><li>the calibration does not belong to "
                            f"these videos (camera moved since calibrating);</li><li>a different point was clicked in Camera "
                            f"{other_cam};</li><li>the two videos do not start on the same frame.</li></ul>The point is not moved.")
                keep = box.addButton("Keep", QMessageBox.AcceptRole)
                again = box.addButton("Click again", QMessageBox.RejectRole)
                box.setDefaultButton(again)
                box.exec()
                if box.clickedButton() is again:
                    return
        pc = PointCam(xy=[float(xy[0]), float(xy[1])], type=typ, size_px=float(d), feature_template_px=feat,
                      disc_ncc=float(score), epi_before=d_before, epi_after=d_after)
        S = 2 * int(round_half_away(d * (1 + 2 * self.project.params.templatePad) / 2)) + 1 if typ == "marker" else feat
        h = (S - 1) // 2
        H, W = frame.shape[:2]
        if xy[0] - h < 1 or xy[1] - h < 1 or xy[0] + h > W or xy[1] + h > H:
            QMessageBox.warning(self, "Too close to the border", f"The template ({S} px) around {pt.name} would leave the image. "
                                "Choose a point further from the border, or a smaller feature template.")
            return
        pt.cams[self.cam] = pc
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.fill_list()
        if self.auto_adv.isChecked():
            if not self._select_next_unplaced() and not self.project.single_camera:
                other_done = all(q.cam(other_cam).placed for q in self.project.points)
                if not other_done:
                    self.tabs.setCurrentIndex(other_cam - 1)
        self.redraw()
        self.ctx.refresh_steps()

    def _hover(self, x, y):
        for it in self._hover_ring:
            try:
                self.view.vb.removeItem(it)
            except Exception:  # noqa: BLE001
                pass
        self._hover_ring = []
        if self.current is None:
            return
        r = self.diam.value() / 2
        from PySide6.QtWidgets import QGraphicsEllipseItem
        from PySide6.QtGui import QPen
        e = QGraphicsEllipseItem(x - r, y - r, 2 * r, 2 * r)
        pen = QPen(QColor(self.current.color), 1)
        pen.setCosmetic(True)
        pen.setStyle(Qt.DashLine)
        e.setPen(pen)
        self.view.vb.addItem(e)
        self._hover_ring = [e]

    # -- drawing ------------------------------------------------------------------------------
    def redraw(self):
        v = self.view
        v.clear_overlay()
        p = self.project
        frame = self.frame(self.cam)
        if frame is None:
            self.banner.setText(f"Camera {self.cam} has no video. Load it in step 1.")
            return
        cur = self.current
        params = p.params_for(self.cam)
        R = params.searchHalfPx
        cal = p.calibration
        other_cam = 3 - self.cam
        if cur is not None and cal is not None and not p.single_camera and cur.cam(other_cam).placed:
            _, _, line = cal.epipolar_check(cur.cam(other_cam).xy, other_cam, frame.shape[:2])
            v.add_line(line[:, 0], line[:, 1], theme.ACCENT, 1.2, Qt.DashLine)
        for pt in p.points:
            pc = pt.cam(self.cam)
            if not pc.placed:
                continue
            x, y = pc.xy
            sel = pt is cur
            col = pt.color
            if pc.type == "marker":
                v.add_circle(x, y, pc.size_px / 2, col, 2.5 if sel else 1.5)
                S = 2 * int(round_half_away(pc.size_px * (1 + 2 * params.templatePad) / 2)) + 1
            else:
                S = pc.feature_template_px or 41
            v.add_cross(x, y, col, 18 if sel else 14)
            if self.show_tpl.isChecked():
                v.add_rect(x - S / 2, y - S / 2, S, S, "#00ffff80", 1)
                v.add_rect(x - R, y - R, 2 * R, 2 * R, "#ffff0080", 1, Qt.DashLine)
            txt = pt.name
            if pc.epi_after is not None:
                txt += f"  (epipolar {pc.epi_after:.1f} px)"
            v.add_text(x + 0.6 * pc.size_px, y - 0.6 * pc.size_px, txt, col)
        placed = sum(pt.cam(self.cam).placed for pt in p.points)
        total = len(p.points)
        if cur is None:
            self.banner.setText("Add a point to start.")
        elif not cur.cam(self.cam).placed:
            i = p.points.index(cur) + 1
            extra = " The cyan dashed line is where it must lie (epipolar line from the other camera)." \
                if cal is not None and not p.single_camera and cur.cam(other_cam).placed else ""
            self.banner.setText(f"Click the centre of <b style='color:{cur.color}'>{cur.name}</b> in Camera {self.cam} "
                                f"({i} of {total}). Markers snap to their exact centre.{extra}")
        else:
            pc = cur.cam(self.cam)
            self.banner.setText(f"<b style='color:{cur.color}'>{cur.name}</b> placed in Camera {self.cam} "
                                f"({placed}/{total} done). Click again to move it, or pick another point in the list.")
        self.banner.setTextFormat(Qt.RichText)
        border = [m for m in p.border_problems() if f"Camera {self.cam} " in m]
        if border:
            set_banner(self.banner, "⚠ " + "<br>⚠ ".join(border), "warn")
        else:
            set_banner(self.banner, None, "info")
        self.banner.setStyleSheet(self.banner.styleSheet().replace("padding: 9px 12px;", "padding: 10px 14px; font-size: 10.5pt;"))
        if cur is not None and cur.cam(self.cam).placed:
            pc = cur.cam(self.cam)
            s = f"{cur.name}: {pc.type}, "
            s += f"diameter {pc.size_px:.0f} px, disc fit NCC {pc.disc_ncc:.2f}" if pc.type == "marker" else \
                f"template {pc.feature_template_px} px"
            if pc.epi_before is not None:
                s += f"\nepipolar distance {pc.epi_before:.2f} px" + (f" → {pc.epi_after:.2f} px after moving" if
                                                                       pc.epi_after != pc.epi_before else "")
            self.info.setText(s)
        else:
            self.info.setText("")
        self.next_btn.setEnabled(p.points_complete())

    def status(self):
        p = self.project
        if not p.points:
            return "todo", "No points yet"
        if p.points_complete():
            if p.border_problems():
                return "warn", "A point is too close to the image border"
            return "done", f"{len(p.points)} point(s) placed"
        return "todo", "Place every point in every camera"

    def shutdown(self):
        self._invalidate()
