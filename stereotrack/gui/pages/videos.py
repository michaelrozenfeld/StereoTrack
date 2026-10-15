"""Step 1: videos."""
from __future__ import annotations

import os

import cv2
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QRadioButton,
                               QScrollArea, QVBoxLayout, QWidget)

from stereotrack.core.proanalyst import camera_from_filename
from stereotrack.core.video import VIDEO_EXTENSIONS, VIDEO_FILTER

from .. import theme
from ..main_window import Page
from ..widgets import Card, Collapsible, PageHeader, Pill, banner, button, dspin, ispin, label


class VideoCard(Card):
    def __init__(self, page, cam: int):
        super().__init__(f"Camera {cam}")
        self.page, self.cam = page, cam
        self.setAcceptDrops(True)
        self.thumb = label("Drop a video here\nor click Choose video…", dim=True)
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setMinimumSize(360, 203)
        self.thumb.setStyleSheet(f"QLabel {{ border: 1px dashed {theme.BORDER2}; border-radius: 10px; background: {theme.BG}; }}")
        self.lay.addWidget(self.thumb)
        self.name = label("", wrap=True)
        self.info = label("", dim=True)
        self.lay.addWidget(self.name)
        self.lay.addWidget(self.info)
        row = QHBoxLayout()
        row.addWidget(button("Choose video…", slot=self.choose))
        self.clear_btn = button("Remove", slot=self.clear)
        row.addWidget(self.clear_btn)
        row.addStretch(1)
        self.lay.addLayout(row)

    def choose(self):
        start = self.page.project.cameras[2 - self.cam].video or self.page.project.folder
        f, _ = QFileDialog.getOpenFileName(self, f"Camera {self.cam} video", os.path.dirname(start) if start else "", VIDEO_FILTER)
        if f:
            self.page.set_video(self.cam, f)

    def clear(self):
        c = self.page.project.cameras[self.cam - 1]
        c.video, c.frame_count, c.width, c.height, c.fps = "", 0, 0, 0, 0.0
        self.page.ctx.mark_dirty()
        self.page.refresh()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith(VIDEO_EXTENSIONS)]
        if not files:
            return
        if len(files) >= 2:
            self.page.add_two(files[:2])
        else:
            self.page.set_video(self.cam, files[0])

    def update_view(self):
        c = self.page.project.cameras[self.cam - 1]
        if not c.video:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("Drop a video here\nor click Choose video…")
            self.name.setText("")
            self.info.setText("")
            self.clear_btn.setEnabled(False)
            return
        self.clear_btn.setEnabled(True)
        self.name.setText(f"<b>{os.path.basename(c.video)}</b><br><span style='color:{theme.FG_DIM}'>{os.path.dirname(c.video)}</span>")
        self.name.setTextFormat(Qt.RichText)
        if not os.path.isfile(c.video):
            self.info.setText("⚠ File not found. Choose it again.")
            return
        dur = c.frame_count / c.fps if c.fps else 0
        self.info.setText(f"{c.width} × {c.height} px   ·   {c.frame_count} frames   ·   {c.fps:.4f} fps reported   ·   {dur:.1f} s")
        cap = cv2.VideoCapture(c.video)
        ok, fr = cap.read()
        cap.release()
        if ok:
            h, w = fr.shape[:2]
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.thumb.setPixmap(QPixmap.fromImage(img).scaled(360, 203, Qt.KeepAspectRatio, Qt.SmoothTransformation))


class VideosPage(Page):
    key = "videos"

    def __init__(self, ctx):
        super().__init__(ctx)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(36, 28, 36, 28)
        lay.setSpacing(16)
        lay.addWidget(PageHeader(1, "Videos", "Load the recordings. With two hardware-synchronized cameras (frame k of "
                                 "Camera 1 = frame k of Camera 2) you get 3D; with one camera you get sub-pixel 2D tracks."))
        mode = QHBoxLayout()
        self.two = QRadioButton("Two cameras (stereo, 3D)")
        self.one = QRadioButton("One camera (2D only)")
        g = QButtonGroup(self)
        g.addButton(self.two)
        g.addButton(self.one)
        self.two.toggled.connect(self._mode)
        mode.addWidget(self.two)
        mode.addWidget(self.one)
        mode.addStretch(1)
        lay.addLayout(mode)
        grid = QGridLayout()
        grid.setSpacing(14)
        self.cards = {1: VideoCard(self, 1), 2: VideoCard(self, 2)}
        grid.addWidget(self.cards[1], 0, 0)
        self.swap_btn = button("", icon="swap", tooltip="Swap Camera 1 and Camera 2", slot=self.swap)
        self.swap_btn.setFixedWidth(40)
        grid.addWidget(self.swap_btn, 0, 1, Qt.AlignCenter)
        grid.addWidget(self.cards[2], 0, 2)
        lay.addLayout(grid)
        rate = Card("Record rate")
        form = QFormLayout()
        self.rate = dspin(30.0, 0.001, 1e6, 1.0, 6, " Hz", "The true capture rate of the cameras. It only sets the time column "
                          "(time = frame / rate); positions and distances do not depend on it.")
        self.rate.valueChanged.connect(self._rate)
        self.rate.setMaximumWidth(220)
        form.addRow("Capture rate", self.rate)
        rate.lay.addLayout(form)
        self.rate_hint = label("", dim=True)
        rate.lay.addWidget(self.rate_hint)
        lay.addWidget(rate)
        self.checks = QVBoxLayout()
        lay.addLayout(self.checks)
        adv = Collapsible("Advanced")
        f2 = QFormLayout()
        w = QWidget()
        w.setLayout(f2)
        self.start = ispin(0, 0, 10 ** 7, tooltip="Frame the points are placed on and tracking starts from (0 = first frame). "
                           "Earlier frames are left empty ('not analysed').")
        self.end = ispin(0, 0, 10 ** 7, tooltip="Last frame to track (0 = to the end of the video).")
        self.start.valueChanged.connect(self._range)
        self.end.valueChanged.connect(self._range)
        f2.addRow("Start frame", self.start)
        f2.addRow("End frame (0 = last)", self.end)
        adv.add(label("Analyse only part of the videos. Points are placed on the start frame.", dim=True))
        adv.add(w)
        lay.addWidget(adv)
        nav = QHBoxLayout()
        nav.addStretch(1)
        self.next_btn = button("Next: calibration  →", primary=True, slot=ctx.next_step)
        nav.addWidget(self.next_btn)
        lay.addLayout(nav)
        lay.addStretch(1)
        self._loading = False

    # -- actions -----------------------------------------------------------------------
    def add_two(self, files):
        cams = [camera_from_filename(f) for f in files]
        if cams == [2, 1]:
            files = files[::-1]
        self.set_video(1, files[0], refresh=False)
        self.set_video(2, files[1])

    def set_video(self, cam, path, refresh=True):
        try:
            guess = camera_from_filename(path)
            if guess and guess != cam and not self.project.cameras[guess - 1].video:
                cam = guess
            self.project.set_video(cam, path)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not open the video", e)
            return
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        if refresh:
            self.refresh()

    def swap(self):
        p = self.project
        a, b = p.cameras
        a.video, b.video = b.video, a.video
        for k in ("fps", "frame_count", "width", "height", "record_rate_hz"):
            va, vb = getattr(a, k), getattr(b, k)
            setattr(a, k, vb)
            setattr(b, k, va)
        if p.points:
            for pt in p.points:
                c1, c2 = pt.cams.get(1), pt.cams.get(2)
                pt.cams = {k: v for k, v in ((1, c2), (2, c1)) if v is not None}
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.refresh()

    def _mode(self):
        if self._loading:
            return
        self.project.single_camera = self.one.isChecked()
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()
        self.refresh()

    def _rate(self, v):
        if self._loading:
            return
        for c in self.project.cameras:
            c.record_rate_hz = float(v)
        self.ctx.mark_dirty()
        self.refresh_checks()

    def _range(self):
        if self._loading:
            return
        self.project.start_frame = self.start.value()
        self.project.end_frame = self.end.value() or None
        self.ctx.mark_dirty()
        self.ctx.project_changed.emit()

    # -- view --------------------------------------------------------------------------
    def on_enter(self):
        self.refresh()

    def refresh(self):
        p = self.project
        self._loading = True
        (self.one if p.single_camera else self.two).setChecked(True)
        self.cards[2].setVisible(not p.single_camera)
        self.swap_btn.setVisible(not p.single_camera)
        for c in self.cards.values():
            c.update_view()
        rate = next((c.record_rate_hz for c in p.active_cameras if c.record_rate_hz), 0) or \
            next((c.fps for c in p.active_cameras if c.fps), 30.0)
        self.rate.setValue(rate)
        for c in p.cameras:
            if c.video and not c.record_rate_hz:
                c.record_rate_hz = rate
        self.start.setValue(p.start_frame)
        self.end.setValue(p.end_frame or 0)
        self._loading = False
        self.refresh_checks()
        self.ctx.refresh_steps()

    def refresh_checks(self):
        while self.checks.count():
            w = self.checks.takeAt(0).widget()
            if w:
                w.deleteLater()
        p = self.project
        msgs = []
        cams = [c for c in p.active_cameras if c.video and os.path.isfile(c.video)]
        fps = [c.fps for c in cams if c.fps]
        if fps:
            self.rate_hint.setText(f"The video file reports {fps[0]:.4f} fps. High-speed cameras often record faster than "
                                   "the mp4 plays back: enter the camera's true rate if it differs.")
        if len(cams) == 2:
            a, b = cams
            if a.frame_count != b.frame_count:
                msgs.append(("warning", f"Frame counts differ ({a.frame_count} vs {b.frame_count}). Frame k of Camera 1 is "
                                        "paired with frame k of Camera 2; check that both videos start on the same frame."))
            if (a.width, a.height) != (b.width, b.height):
                msgs.append(("info", f"Image sizes differ ({a.width}×{a.height} vs {b.width}×{b.height})."))
            if a.video == b.video:
                msgs.append(("problem", "Both cameras use the same video file."))
        if len(cams) == len(p.active_cameras) and not msgs:
            msgs.append(("ok", "Videos ready."))
        for lvl, m in msgs:
            self.checks.addWidget(Pill(m, lvl))
        self.next_btn.setEnabled(len(cams) == len(p.active_cameras))

    def status(self):
        p = self.project
        cams = [c for c in p.active_cameras if c.video and os.path.isfile(c.video)]
        if len(cams) == len(p.active_cameras):
            return "done", f"{len(cams)} video(s)"
        return "todo", "Load the video(s)"
