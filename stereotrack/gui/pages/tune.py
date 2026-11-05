"""Step 4: preview & tune. The production tracker runs from the start frame
to the frame shown (TM_Step1_Setup's tuning window)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QScrollArea, QSlider, QSplitter, QTabBar,
                               QVBoxLayout, QWidget)

from stereotrack.core.tracker import FLAG_NAMES, TEMPLATE_SOURCE_NAMES, TrackParams

from .. import theme
from ..main_window import Page
from ..widgets import Card, Collapsible, PageHeader, Timeline, VideoView, banner, button, dspin, ispin, label
from ..workers import PreviewEngine

TIPS = {
    "search": "Largest prediction error allowed, as a fraction of the marker diameter. Raise it when fast motion gives "
              "'search edge' flags; lower it when a neighbour enters the window ('ambiguous'). Keep it below half the closest "
              "distance between points.",
    "ncc": "Minimum peak normalized cross-correlation. Lower slightly if many 'low NCC' gaps appear on frames that look "
           "fine; raise if wrong matches are accepted.",
    "margin": "How much the best peak must beat the next-best peak (NCC units). Raise against identity swaps; lower if "
              "'ambiguous' flags appear with no neighbour in the window.",
    "coast": "Frames a lost point is extrapolated (with a growing window) before it counts as lost.",
    "mode": "Anchored (recommended): the original template wins whenever confident (no drift); a re-cut 'current' template "
            "takes over only when the original fails. Fixed: original only. Every frame: re-cut every frame (drifts; for "
            "comparison only).",
    "subpix": "Sub-pixel peak fit: Gaussian (parabola through the logs) or parabolic. Nearly identical.",
    "pad": "Background around a marker in the template, as a fraction of its diameter on each side. The dark-to-light edge "
           "must be inside the template.",
    "scale": "Each frame the original template is also tried this much smaller and larger, so it follows markers that grow "
             "or shrink with distance. 0 turns size-following off (not recommended).",
    "update": "Anchored mode refreshes the current template only while it still matches at least this well (fixed at 0.9 "
              "in the MATLAB code).",
    "excl": "Exclusion radius and collision distance, as a fraction of the diameter (fixed at 0.5 in the MATLAB code).",
    "robust": "Not in the MATLAB code (off = MATLAB behaviour, exactly). Recommended for fast, jerky or partly hidden "
              "motion:\n• a point the speed prediction misses is also looked for where it was last seen, where its last "
              "step would take it, and where the other points say it is\n• when every point is lost, they are searched "
              "for together as a pattern (identities kept), further each frame\n• the current template is kept on the "
              "original's position, so it does not drift off the marker (several px on the lab's delta video)\n"
              "• markers close to the image border stay trackable\nMatches are still accepted only when confident and "
              "unambiguous.",
    "shape": "Square (MATLAB): every template pixel is compared. Circle: only the pixels within the circle inscribed in "
             "the template, so the compared area is the same at any rotation of the part (the square's corners turn the "
             "most). Recommended when markers rotate and something with strong contrast (an edge, a line, texture) is near "
             "them; combine with a smaller template padding (about 0.25) so the circle holds little background.",
    "rotation": "Not in the MATLAB code (0 = off). Each frame the original template is also tried turned this many degrees "
                "each way from its last best angle, as the scale search does for size (uses a circular template). Keeps the "
                "NCC high on rotating parts, at about twice the tracking time; on footage with strong straight edges near "
                "the markers a circular template alone was steadier in tests.",
    "lostmax": "Robust tracking: how far from where the points were last seen the group search may reach, in search "
               "half-sizes. Larger finds points after longer or faster losses, with more risk of a wrong match.",
    "recovery": "Points move together: after max coast frames, a lost point's search follows the mean motion of the others "
                "(right for one rigid, translating body such as a delta end effector — the MATLAB behaviour). Independent: "
                "each point keeps its own extrapolation (use for points on different links, e.g. a 2RR robot).",
}


class TunePage(Page):
    key = "tune"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.cam = 1
        self.engine = PreviewEngine()
        self.engine.result.connect(self._result)
        self.engine.progress.connect(self._progress)
        self.engine.error.connect(lambda m: self.status_lbl.setText(f"<span style='color:{theme.BAD}'>⚠ {m}</span>"))
        self._last = None
        self._configured = None
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(250)
        self._debounce.timeout.connect(self._reconfigure)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        top.addWidget(PageHeader(4, "Preview & tune"))
        self.tabs = QTabBar()
        self.tabs.addTab("Camera 1")
        self.tabs.addTab("Camera 2")
        self.tabs.currentChanged.connect(self._tab)
        top.addSpacing(16)
        top.addWidget(self.tabs)
        top.addStretch(1)
        self.full_btn = button("Preview to the end", tooltip="Track the whole video now to find every problem frame "
                                                             "(fills the colour strip)", slot=self.preview_all)
        top.addWidget(self.full_btn)
        top.addWidget(button("Fit (F)", slot=lambda: self.view.fit()))
        ll.addLayout(top)
        ll.addWidget(label("Yellow = search window around the prediction (+) · cyan = template at the match · lines = tracked "
                           "paths. Check the fastest motion and the frames where points come closest. The strip under the "
                           "timeline shows each point's status for the frames previewed so far.", dim=True))
        self.view = VideoView()
        ll.addWidget(self.view, 1)
        self.timeline = Timeline()
        self.timeline.frame_changed.connect(self._frame)
        self.timeline.next_problem.connect(self._problem)
        ll.addWidget(self.timeline)
        self.status_lbl = label("")
        self.status_lbl.setTextFormat(Qt.RichText)
        ll.addWidget(self.status_lbl)
        split.addWidget(left)

        right = QScrollArea()
        right.setWidgetResizable(True)
        right.setMinimumWidth(360)
        right.setMaximumWidth(440)
        rw = QWidget()
        right.setWidget(rw)
        rl = QVBoxLayout(rw)
        rl.setContentsMargins(6, 0, 4, 0)
        s = Card("Settings")
        self.which = label("", dim=True)
        s.lay.addWidget(self.which)
        f = QFormLayout()
        self.search = QSlider(Qt.Horizontal)
        self.search.setRange(10, 150)
        self.search.setToolTip(TIPS["search"])
        self.search.valueChanged.connect(self._search_changed)
        self.search_lbl = label("", dim=True)
        f.addRow("Search area", self.search)
        f.addRow("", self.search_lbl)
        self.ncc = dspin(0.7, -1, 0.99, 0.05, 2, "", TIPS["ncc"])
        f.addRow("Strictness (min NCC)", self.ncc)
        self.robust = QCheckBox("Robust tracking (fast, jerky or partly hidden motion)")
        self.robust.setToolTip(TIPS["robust"])
        f.addRow("", self.robust)
        s.lay.addLayout(f)
        adv = Collapsible("Advanced (all parameters)")
        af = QFormLayout()
        aw = QWidget()
        aw.setLayout(af)
        self.margin = dspin(0.1, 0, 2, 0.02, 3, "", TIPS["margin"])
        self.coast = ispin(8, 1, 500, 1, " frames", TIPS["coast"])
        self.mode = QComboBox()
        self.mode.addItems(["Anchored", "Fixed", "Every frame"])
        self.mode.setToolTip(TIPS["mode"])
        self.subpix = QComboBox()
        self.subpix.addItems(["Gaussian", "Parabolic"])
        self.subpix.setToolTip(TIPS["subpix"])
        self.pad = dspin(0.5, 0.1, 3, 0.05, 2, " × D", TIPS["pad"])
        self.scale = dspin(0.02, 0, 0.2, 0.005, 3, "", TIPS["scale"])
        self.upd = dspin(0.9, 0, 1, 0.01, 2, "", TIPS["update"])
        self.shape = QComboBox()
        self.shape.addItems(["Square (MATLAB)", "Circle"])
        self.shape.setToolTip(TIPS["shape"])
        self.rot = dspin(0.0, 0, 15, 0.5, 1, "°", TIPS["rotation"])
        self.excl = dspin(0.5, 0.1, 2, 0.05, 2, " × D", TIPS["excl"])
        self.recovery = QComboBox()
        self.recovery.addItems(["Points move together (rigid)", "Independent points"])
        self.recovery.setToolTip(TIPS["recovery"])
        self.unlink = QCheckBox("Different settings for each camera")
        self.unlink.setToolTip("Off: both cameras use the same settings. On: each camera has its own (as MATLAB's Step 1, "
                               "run once per camera); the panel then edits the camera shown in the tab above.")
        self.unlink.toggled.connect(self._unlink_changed)
        self.override = QCheckBox("Set search half-size in pixels per camera")
        self.ov1 = dspin(18, 2, 2000, 1, 1, " px (Cam1)")
        self.ov2 = dspin(18, 2, 2000, 1, 1, " px (Cam2)")
        af.addRow("Min peak margin", self.margin)
        af.addRow("Max coast", self.coast)
        af.addRow("Template update", self.mode)
        af.addRow("Sub-pixel fit", self.subpix)
        af.addRow("Template padding", self.pad)
        af.addRow("Scale search step", self.scale)
        af.addRow("Template shape", self.shape)
        af.addRow("Rotation search step", self.rot)
        af.addRow("Refresh current ≥", self.upd)
        af.addRow("Exclusion / collision", self.excl)
        af.addRow("Lost-point recovery", self.recovery)
        self.lostmax = dspin(6.0, 2.0, 20.0, 0.5, 1, " × search", TIPS["lostmax"])
        af.addRow("Robust: group search up to", self.lostmax)
        af.addRow(self.unlink)
        af.addRow(self.override)
        af.addRow("", self.ov1)
        af.addRow("", self.ov2)
        adv.add(aw)
        adv.add(button("Restore defaults", slot=self.restore_defaults))
        s.lay.addWidget(adv)
        rl.addWidget(s)
        for w in (self.ncc, self.margin, self.pad, self.scale, self.upd, self.excl, self.ov1, self.ov2, self.rot):
            w.valueChanged.connect(self._param_changed)
        self.coast.valueChanged.connect(self._param_changed)
        self.robust.toggled.connect(self._param_changed)
        self.lostmax.valueChanged.connect(self._param_changed)
        for w in (self.mode, self.subpix, self.recovery, self.shape):
            w.currentIndexChanged.connect(self._param_changed)
        self.override.toggled.connect(self._param_changed)

        c = Card("Correlation surface")
        c.lay.addWidget(label("A good match is one sharp bright peak. A second bright spot means a neighbour is inside the "
                              "window; a flat top means the template size is wrong.", dim=True))
        self.sel = QComboBox()
        self.sel.currentIndexChanged.connect(lambda _: self._draw_surface())
        c.lay.addWidget(self.sel)
        self.surf = pg.GraphicsLayoutWidget()
        self.surf.setMinimumHeight(260)
        self.svb = self.surf.addViewBox()
        self.svb.setAspectLocked(True)
        self.svb.invertY(True)
        self.svb.setMenuEnabled(False)
        self.simg = pg.ImageItem()
        self.simg.setColorMap(pg.colormap.get("viridis"))
        self.svb.addItem(self.simg)
        self._surf_items = []
        c.lay.addWidget(self.surf)
        self.surf_lbl = label("", dim=True)
        c.lay.addWidget(self.surf_lbl)
        rl.addWidget(c)
        rl.addStretch(1)
        self.go = button("Looks good → Track", primary=True, slot=ctx.next_step)
        rl.addWidget(self.go)
        split.addWidget(right)
        split.setStretchFactor(0, 1)

        for seq, fn in (("Left", lambda: self.timeline.step(-1)), ("Right", lambda: self.timeline.step(1)),
                        ("Shift+Left", lambda: self.timeline.step(-10)), ("Shift+Right", lambda: self.timeline.step(10)),
                        ("PgUp", lambda: self.timeline.step(-100)), ("PgDown", lambda: self.timeline.step(100)),
                        ("Home", lambda: self.timeline.set_frame(0)), ("End", lambda: self.timeline.set_frame(10 ** 9)),
                        ("N", lambda: self._problem(1)), ("Shift+N", lambda: self._problem(-1)), ("F", self.view.fit)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self._loading = False

    # -- settings <-> project -----------------------------------------------------------------
    def _params_obj(self):
        """The settings the panel edits: the active camera's own when cameras
        are unlinked, otherwise the shared ones."""
        p = self.project
        if p.per_camera_params:
            if self.cam not in p.per_camera_params:
                import copy
                p.per_camera_params[self.cam] = copy.deepcopy(p.params)
            return p.per_camera_params[self.cam]
        return p.params

    def _unlink_changed(self, on):
        if self._loading:
            return
        import copy
        p = self.project
        if on:
            p.per_camera_params = {c: copy.deepcopy(p.params) for c in p.camera_ids}
        else:
            if p.per_camera_params:
                p.params = copy.deepcopy(self._params_obj())
            p.per_camera_params = None
        self.ctx.mark_dirty()
        self._load_settings()
        self._reconfigure()

    def _load_settings(self):
        p = self.project
        q = self._params_obj()
        self._loading = True
        unlinked = bool(p.per_camera_params) and not p.single_camera
        self.unlink.setChecked(unlinked)
        self.unlink.setVisible(not p.single_camera)
        self.which.setText(f"<b style='color:{theme.WARN}'>Editing Camera {self.cam}'s own settings</b> (cameras have "
                           "different settings; see Advanced)" if unlinked else
                           ("Same settings for both cameras." if not p.single_camera else ""))
        self.which.setTextFormat(Qt.RichText)
        self.search.setValue(int(round(p.search_factor * 100)))
        self.ncc.setValue(q.nccMin)
        self.margin.setValue(q.marginMin)
        self.coast.setValue(q.maxCoast)
        self.mode.setCurrentText(q.updateMode)
        self.subpix.setCurrentText(q.subpixel)
        self.pad.setValue(q.templatePad)
        self.scale.setValue(q.scaleStep)
        self.shape.setCurrentIndex(1 if q.templateShape == "circle" else 0)
        self.rot.setValue(q.rotationStep)
        self.upd.setValue(q.updateNccMin)
        self.excl.setValue(q.exclusionFactor)
        self.recovery.setCurrentIndex(0 if q.recovery == "rigid" else 1)
        self.robust.setChecked(bool(q.robust))
        self.lostmax.setValue(q.lostSearchMax)
        self.lostmax.setEnabled(bool(q.robust))
        self.override.setChecked(bool(p.search_override_px))
        self.ov1.setValue(p.search_override_px.get(1, p.params_for(1).searchHalfPx))
        self.ov2.setValue(p.search_override_px.get(2, p.params_for(2).searchHalfPx if not p.single_camera else 18))
        self.ov2.setVisible(not p.single_camera)
        self._loading = False
        self._update_search_label()

    def _store_settings(self):
        p = self.project
        q = self._params_obj()
        q.nccMin = self.ncc.value()
        q.marginMin = self.margin.value()
        q.maxCoast = self.coast.value()
        q.updateMode = self.mode.currentText()
        q.subpixel = self.subpix.currentText()
        q.templatePad = self.pad.value()
        q.scaleStep = self.scale.value()
        q.templateShape = "circle" if self.shape.currentIndex() == 1 else "square"
        q.rotationStep = self.rot.value()
        q.updateNccMin = self.upd.value()
        q.exclusionFactor = self.excl.value()
        q.recovery = "rigid" if self.recovery.currentIndex() == 0 else "independent"
        q.robust = self.robust.isChecked()
        q.lostSearchMax = self.lostmax.value()
        self.lostmax.setEnabled(q.robust)
        p.search_factor = self.search.value() / 100
        if self.override.isChecked():
            p.search_override_px = {1: self.ov1.value()}
            if not p.single_camera:
                p.search_override_px[2] = self.ov2.value()
        else:
            p.search_override_px = {}
        self.ctx.mark_dirty()

    def _update_search_label(self):
        p = self.project
        f = self.search.value() / 100
        parts = []
        for c in p.camera_ids:
            parts.append(f"Cam{c} {p.params_for(c).searchHalfPx:g} px")
        src = "override" if p.search_override_px else f"{f:.2f} × marker diameter"
        self.search_lbl.setText(f"{src}  →  half-size {', '.join(parts)}")

    def _search_changed(self):
        if self._loading:
            return
        self.override.blockSignals(True)
        self.override.setChecked(False)
        self.override.blockSignals(False)
        self._param_changed()

    def _param_changed(self, *_):
        if self._loading:
            return
        self._store_settings()
        self._update_search_label()
        self._debounce.start()

    def restore_defaults(self):
        p = self.project
        d = TrackParams()
        p.params = d
        p.per_camera_params = None
        p.search_factor = 0.4
        p.search_override_px = {}
        self._load_settings()
        self.ctx.mark_dirty()
        self._reconfigure()

    # -- preview ------------------------------------------------------------------------------
    def on_enter(self):
        p = self.project
        if not p.points_complete():
            self.status_lbl.setText(f"<span style='color:{theme.WARN}'>Place every point in every camera first (step 3).</span>")
        self.tabs.setTabVisible(1, not p.single_camera)
        if p.single_camera:
            self.cam = 1
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(self.cam - 1)
        self.tabs.blockSignals(False)
        self._load_settings()
        self.sel.blockSignals(True)
        self.sel.clear()
        self.sel.addItems(p.point_names)
        self.sel.blockSignals(False)
        self._reconfigure()

    def _tab(self, i):
        self.cam = i + 1
        self._load_settings()
        self._reconfigure()

    def _reconfigure(self):
        p = self.project
        c = p.cameras[self.cam - 1]
        if not c.video or not p.points_complete():
            self.view.set_frame(None)
            return
        try:
            cfg = p.camera_config(self.cam)
        except ValueError as e:
            self.status_lbl.setText(str(e))
            return
        n = c.frame_count or 1
        if p.end_frame is not None:
            n = min(n, p.end_frame + 1)
        key = (self.cam, c.video, n)
        self.timeline.set_range(n, p.start_frame)
        self.engine.configure(c.video, cfg, n)
        self._n = n
        self.timeline.strip.set_flags(np.full((n, cfg.M), 255, np.uint8), p.point_names, n)
        k = self.timeline.frame if self._configured == key else p.start_frame
        self._configured = key
        self._last = None
        self.timeline.set_frame(max(k, p.start_frame), emit=False)
        self.engine.request(self.timeline.frame)

    def _frame(self, k):
        self.engine.request(k)

    def preview_all(self):
        self.timeline.set_frame(10 ** 9)

    def _progress(self, upto, req):
        if upto < req:
            self.status_lbl.setText(f"Tracking preview: frame {upto} of {req} …")

    def _result(self, r):
        self._last = r
        self.timeline.strip.set_flags(r["flags"], self.project.point_names, self._n)
        self.timeline.strip.set_cursor(self.timeline.frame)
        self.view.set_frame(r["image"])
        self._draw(r)
        self._draw_surface()

    def _draw(self, r):
        v = self.view
        v.clear_overlay()
        p = self.project
        k = r["frame"]
        X, Y = r["X"], r["Y"]
        s = p.start_frame
        o = r["output"]
        names = p.point_names
        for m, pt in enumerate(p.points):
            v.add_line(X[s:k + 1, m], Y[s:k + 1, m], pt.color, 1.2)
        if o is not None:
            for m, pt in enumerate(p.points):
                R = o.R[m]
                px, py = o.pred[m]
                v.add_rect(px - R, py - R, 2 * R, 2 * R, "#ffff00", 1.2)
                v.add_cross(px, py, "#ff00ff", 10)
                ok = np.isfinite(o.xy[m, 0])
                if ok:
                    b = o.box[m]
                    v.add_rect(b[0], b[1], b[2], b[3], "#00ffff", 1.2)
                    v.add_cross(o.xy[m, 0], o.xy[m, 1], "#00ff00", 14)
                col = "#52ff8a" if ok else theme.BAD
                v.add_text(px + R + 4, py - R, f"{names[m]}  NCC {o.peak[m]:.2f}  {FLAG_NAMES[o.flag[m]]}", col, anchor=(0, 0))
        upto = r["upto"]
        seg = slice(s, upto + 1)
        parts = []
        for m, n in enumerate(names):
            pts = X[seg, m]
            parts.append(f"{n} {100 * np.mean(np.isfinite(pts)):.1f}%" if pts.size else f"{n} –")
        msg = f"Frame {k}. Tracked so far (frames {s}–{upto}): " + ", ".join(parts)
        warn = []
        R = p.params_for(self.cam).searchHalfPx
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                d = np.hypot(X[seg, a] - X[seg, b], Y[seg, a] - Y[seg, b])
                if np.isfinite(d).any() and np.nanmin(d) < 2 * R:
                    i = int(np.nanargmin(d)) + s
                    warn.append(f"⚠ {names[a]} and {names[b]} come {np.nanmin(d):.0f} px apart (frame {i}), less than twice the "
                                "search half-size: a neighbour can fall inside the search window there.")
        txt = msg + ("".join(f"<br><span style='color:{theme.BAD}'>{w}</span>" for w in warn))
        if o is None and k < self.timeline.frame:
            txt = f"Tracking preview: frame {k} of {self.timeline.frame} …<br>" + txt
        self.status_lbl.setText(txt)

    def _draw_surface(self):
        for it in self._surf_items:
            self.svb.removeItem(it)
        self._surf_items = []
        r = self._last
        i = self.sel.currentIndex()
        if r is None or r["output"] is None or i < 0:
            self.simg.clear()
            self.surf_lbl.setText("")
            return
        o = r["output"]
        sd = o.surf[i] if i < len(o.surf) else None
        if sd is None or sd["V"] is None:
            self.simg.clear()
            self.surf_lbl.setText("No correlation: the search window is outside the frame.")
            return
        V = sd["V"]
        self.simg.setImage(V, autoLevels=False, levels=(max(-0.2, float(np.nanmin(V))), 1.0))
        self.simg.setRect(sd["p0"][0] - 0.5, sd["p0"][1] - 0.5, V.shape[1], V.shape[0])
        R = o.R[i]
        px, py = o.pred[i]
        rect = pg.QtWidgets.QGraphicsRectItem(px - R, py - R, 2 * R, 2 * R)
        pen = pg.mkPen("#ffff00", width=1.5)
        pen.setCosmetic(True)
        rect.setPen(pen)
        self.svb.addItem(rect)
        self._surf_items.append(rect)
        if np.isfinite(o.xy[i, 0]):
            from PySide6.QtGui import QPen
            from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem
            from ..widgets import _cross_path
            sc = QGraphicsPathItem(_cross_path(9))          # thin + at the match, constant on-screen size
            sc.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            pen = QPen(pg.mkColor("k"), 1)
            pen.setCosmetic(True)
            sc.setPen(pen)
            sc.setPos(o.xy[i, 0], o.xy[i, 1])
            self.svb.addItem(sc)
            self._surf_items.append(sc)
        self.svb.autoRange(padding=0.02)
        self.surf_lbl.setText(f"{self.project.point_names[i]}: peak {o.peak[i]:.3f}, margin {o.margin[i]:.3f} "
                              f"({TEMPLATE_SOURCE_NAMES[sd['src']]} template), scale {o.scale[i]:.3f}")

    def _problem(self, direction):
        r = self._last
        if r is None:
            return
        f = r["flags"]
        k = self.timeline.frame
        bad = np.any((f != 0) & (f != 255) & (f != 8), axis=1)
        idx = np.flatnonzero(bad)
        nxt = idx[idx > k] if direction > 0 else idx[idx < k][::-1]
        if nxt.size:
            self.timeline.set_frame(int(nxt[0]))
        else:
            self.ctx.statusBar().showMessage(f"No flagged frame {'after' if direction > 0 else 'before'} frame {k} in the "
                                             f"previewed range ({self.project.start_frame}–{r['upto']}). "
                                             "Use 'Preview to the end' to check the whole video.", 6000)

    def status(self):
        p = self.project
        if not p.points_complete():
            return "locked" if not p.points else "todo", "Place the points first"
        return "done", "Optional: check settings on hard frames"

    def shutdown(self):
        self.engine.stop()
