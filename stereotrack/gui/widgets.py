"""Shared widgets: zoomable video view with overlays, flag strip, timeline,
collapsible Advanced section, cards and small helpers."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGraphicsEllipseItem, QGraphicsRectItem,
                               QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from . import theme

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True, background=theme.BG, foreground=theme.FG_DIM)


def label(text="", dim=False, h1=False, h2=False, wrap=True, rich=False) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    if rich:
        lab.setTextFormat(Qt.RichText)
        lab.setOpenExternalLinks(True)
    if dim:
        lab.setProperty("dim", True)
    if h1:
        lab.setProperty("h1", True)
    if h2:
        lab.setProperty("h2", True)
    return lab


def button(text, primary=False, danger=False, tooltip="", slot=None) -> QPushButton:
    b = QPushButton(text)
    if primary:
        b.setProperty("primary", True)
    if danger:
        b.setProperty("danger", True)
    if tooltip:
        b.setToolTip(tooltip)
    if slot:
        b.clicked.connect(slot)
    b.setCursor(Qt.PointingHandCursor)
    return b


def hline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setStyleSheet(f"color: {theme.BORDER};")
    return f


def dspin(value, lo, hi, step=0.1, decimals=2, suffix="", tooltip="") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    if tooltip:
        s.setToolTip(tooltip)
    s.setKeyboardTracking(False)
    s.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
    return s


def ispin(value, lo, hi, step=1, suffix="", tooltip="") -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(int(value))
    if suffix:
        s.setSuffix(suffix)
    if tooltip:
        s.setToolTip(tooltip)
    s.setKeyboardTracking(False)
    return s


class Card(QFrame):
    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(14, 12, 14, 12)
        self.lay.setSpacing(8)
        if title:
            self.lay.addWidget(label(title, h2=True))


class Collapsible(QWidget):
    """'▸ Advanced' section: hidden until clicked, remembers nothing."""

    toggled = Signal(bool)

    def __init__(self, title="Advanced", parent=None, expanded=False):
        super().__init__(parent)
        self._title = title
        self.btn = QToolButton()
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.setStyleSheet(f"QToolButton {{ color: {theme.ACCENT}; font-weight: 600; }}")
        self.btn.clicked.connect(self._toggle)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(12, 2, 0, 2)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.btn, 0, Qt.AlignLeft)
        lay.addWidget(self.body)
        self._toggle(expanded)

    def _toggle(self, on):
        self.btn.setText(("▾ " if on else "▸ ") + self._title)
        self.body.setVisible(bool(on))
        self.toggled.emit(bool(on))

    def add(self, w):
        self.body_lay.addWidget(w)
        return w


def gpu_video_enabled() -> bool:
    """OpenGL rendering for the video views (scaling 1080p frames on the CPU
    manages only a few frames per second). Off on platforms without a GPU
    context, when STEREOTRACK_NO_GL is set, or when switched off in Tools."""
    import os
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QGuiApplication
    if os.environ.get("STEREOTRACK_NO_GL"):
        return False
    if QGuiApplication.platformName() in ("offscreen", "minimal", "vnc"):
        return False
    v = QSettings("LE-RRO", "StereoTrack").value("gpu_video", True)
    return v not in (False, "false", "0", 0)


class FrameItem(pg.GraphicsObject):
    """Shows a BGR (or grey) uint8 frame without converting it: Qt reads the
    numpy buffer directly (QImage Format_BGR888), at full resolution."""

    def __init__(self):
        super().__init__()
        self._qimg = None
        self._buf = None
        self._rect = QRectF(0, 0, 1, 1)

    def set_array(self, a: np.ndarray | None):
        from PySide6.QtGui import QImage
        if a is None:
            self._qimg = self._buf = None
        else:
            a = np.ascontiguousarray(a)
            h, w = a.shape[:2]
            fmt = QImage.Format_Grayscale8 if a.ndim == 2 else QImage.Format_BGR888
            self._buf, self._qimg = a, QImage(a.data, w, h, a.strides[0], fmt)   # buffer kept alive
            if self._rect.width() != w or self._rect.height() != h:
                self.prepareGeometryChange()
                self._rect = QRectF(0, 0, w, h)
        self.update()

    def boundingRect(self):
        return self._rect

    def paint(self, p, *args):
        if self._qimg is not None:
            p.drawImage(self._rect, self._qimg)


def _cross_path(half: float, diagonal: bool = False):
    from PySide6.QtGui import QPainterPath
    path = QPainterPath()
    if diagonal:
        path.moveTo(-half, -half)
        path.lineTo(half, half)
        path.moveTo(-half, half)
        path.lineTo(half, -half)
    else:
        path.moveTo(-half, 0)
        path.lineTo(half, 0)
        path.moveTo(0, -half)
        path.lineTo(0, half)
    return path


class VideoView(pg.GraphicsLayoutWidget):
    """A frame with overlays, in MATLAB pixel coordinates: the centre of the
    top-left pixel is (1, 1). Wheel zooms, right/middle-drag pans, double
    click fits. Emits clicked(x, y) for left clicks (not drags).

    Rendering is on the GPU when available, and overlay items are reused from
    frame to frame (clear_overlay hides them; add_* shows and updates them),
    so playback runs at full resolution."""

    clicked = Signal(float, float)
    hovered = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gpu = False
        if gpu_video_enabled():
            try:
                self.useOpenGL(True)
                self.gpu = True
            except Exception:  # noqa: BLE001 - fall back to the CPU renderer
                pass
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.vb = self.addViewBox()
        self.vb.setAspectLocked(True)
        self.vb.invertY(True)
        self.vb.setMenuEnabled(False)
        self.img = FrameItem()
        self.img.setPos(0.5, 0.5)
        self.vb.addItem(self.img)
        self._pool: dict[str, list] = {}
        self._used: dict[str, int] = {}
        self._shape = None
        self.scene().sigMouseClicked.connect(self._on_click)
        self.scene().sigMouseMoved.connect(self._on_move)
        self.placeholder = pg.TextItem("No video", color=theme.FG_DIM, anchor=(0.5, 0.5))
        self.placeholder.setFont(QFont("Segoe UI", 14))
        self.vb.addItem(self.placeholder)
        self.placeholder.setPos(0, 0)

    def set_frame(self, frame_bgr: np.ndarray | None, fit: bool = False):
        if frame_bgr is None:
            self.img.set_array(None)
            self.placeholder.setVisible(True)
            return
        self.placeholder.setVisible(False)
        self.img.set_array(frame_bgr)
        new_shape = frame_bgr.shape[:2]
        if fit or new_shape != self._shape:
            self._shape = new_shape
            self.fit()

    def fit(self):
        if self._shape is not None:
            h, w = self._shape
            self.vb.setRange(QRectF(0.5, 0.5, w, h), padding=0.01)

    def zoom_to(self, x, y, half=80):
        self.vb.setRange(QRectF(x - half, y - half, 2 * half, 2 * half), padding=0)

    def mouseDoubleClickEvent(self, ev):
        self.fit()
        ev.accept()

    def _on_click(self, ev):
        if ev.button() != Qt.LeftButton or ev.double():
            return
        p = self.vb.mapSceneToView(ev.scenePos())
        if self.vb.sceneBoundingRect().contains(ev.scenePos()):
            self.clicked.emit(p.x(), p.y())

    def _on_move(self, pos):
        if self.vb.sceneBoundingRect().contains(pos):
            p = self.vb.mapSceneToView(pos)
            self.hovered.emit(p.x(), p.y())

    # -- overlays (pooled) ---------------------------------------------------------------
    def clear_overlay(self):
        for kind, items in self._pool.items():
            for it in items[:self._used.get(kind, 0)]:
                it.setVisible(False)
            self._used[kind] = 0

    def _take(self, kind, factory):
        items = self._pool.setdefault(kind, [])
        i = self._used.get(kind, 0)
        if i < len(items):
            it = items[i]
        else:
            it = factory()
            self.vb.addItem(it)
            items.append(it)
        self._used[kind] = i + 1
        it.setVisible(True)
        return it

    @staticmethod
    def _pen(color, width, style=Qt.SolidLine):
        pen = QPen(QColor(color), width)
        pen.setCosmetic(True)
        pen.setStyle(style)
        return pen

    def add_rect(self, x0, y0, w, h, color, width=1.5, style=Qt.SolidLine):
        r = self._take("rect", QGraphicsRectItem)
        r.setRect(x0, y0, w, h)
        r.setPen(self._pen(color, width, style))
        return r

    def add_circle(self, x, y, radius, color, width=1.5, fill=None):
        e = self._take("circle", QGraphicsEllipseItem)
        e.setRect(x - radius, y - radius, 2 * radius, 2 * radius)
        e.setPen(self._pen(color, width))
        e.setBrush(QBrush(QColor(fill)) if fill else QBrush(Qt.NoBrush))
        return e

    def add_cross(self, x, y, color, size=14, width=1.0, diagonal=False):
        """Hairline + (or x) of constant on-screen size, centred exactly on (x, y)."""
        from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem

        def make():
            it = QGraphicsPathItem()
            it.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            it.setZValue(10)
            it.half = None
            return it
        it = self._take("xcross" if diagonal else "cross", make)
        half = size / 2
        if it.half != half:
            it.setPath(_cross_path(half, diagonal))
            it.half = half
        it.setPen(self._pen(color, width))
        it.setPos(x, y)
        return it

    def add_marker(self, x, y, color, symbol="+", size=14, width=1.0):
        if symbol == "+":
            return self.add_cross(x, y, color, size)
        if symbol == "x":
            return self.add_cross(x, y, color, size, diagonal=True)
        s = self._take("scatter_" + symbol, pg.ScatterPlotItem)
        s.setData([x], [y], symbol=symbol, size=size, pen=pg.mkPen(color, width=width),
                  brush=pg.mkBrush(color) if symbol in ("o", "s", "t") else None)
        return s

    def add_line(self, xs, ys, color, width=1.5, style=Qt.SolidLine):
        it = self._take("line", pg.PlotDataItem)
        it.setData(np.asarray(xs, float), np.asarray(ys, float), connect="finite")
        it.setPen(pg.mkPen(color, width=width, style=style))
        return it

    def add_text(self, x, y, text, color=theme.FG, anchor=(0, 1), bg="#000000a0", size=9, bold=True):
        def make():
            t = pg.TextItem("")
            t.setZValue(11)
            t.fontkey = None
            return t
        t = self._take("text", make)
        if t.fontkey != (size, bold):
            f = QFont("Segoe UI", size)
            f.setBold(bold)
            t.setFont(f)
            t.fontkey = (size, bold)
        t.setText(text, color=color)
        t.fill = pg.mkBrush(bg) if bg else pg.mkBrush(None)
        t.setAnchor(anchor)
        t.setPos(x, y)
        return t


class FlagStrip(QWidget):
    """Thin per-point strips coloured by flag code along the frame axis, with a
    cursor. Click to seek."""

    seek = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(12)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.flags: np.ndarray | None = None   # (frames, rows); 255 = unknown
        self.labels: list[str] = []
        self.n = 1
        self.cursor = 0
        self._img = None
        self.setMouseTracking(True)

    def set_flags(self, flags: np.ndarray | None, labels=None, n_frames=None):
        self.flags = flags
        self.labels = labels or []
        if n_frames:
            self.n = max(int(n_frames), 1)
        elif flags is not None:
            self.n = max(flags.shape[0], 1)
        rows = 0 if flags is None else flags.shape[1]
        self.setFixedHeight(max(12, 7 * rows + 2))
        self._img = None
        self.update()

    def set_cursor(self, k):
        self.cursor = int(k)
        self.update()

    def _render(self, w):
        from PySide6.QtGui import QImage
        f = self.flags
        rows = f.shape[1]
        cols = np.array([QColor(c).getRgb()[:3] for c in theme.FLAG_COLORS] + [(43, 45, 51)], np.uint8)
        # bin frames to pixels: worst flag (highest code, ignoring 'unknown') per bin
        edges = np.linspace(0, f.shape[0], w + 1).astype(int)
        img = np.zeros((rows, w, 3), np.uint8)
        for x in range(w):
            a, b = edges[x], max(edges[x + 1], edges[x] + 1)
            seg = f[a:b]
            if seg.size == 0:
                img[:, x] = cols[-1]
                continue
            known = np.where(seg == 255, -1, seg.astype(int))
            worst = known.max(axis=0)
            for r in range(rows):
                img[r, x] = cols[worst[r]] if worst[r] >= 0 else cols[-1]
        self._img = QImage(np.ascontiguousarray(img).data, w, rows, 3 * w, QImage.Format_RGB888).copy()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG2))
        if self.flags is not None and self.flags.size:
            w = max(self.width(), 1)
            if self._img is None or self._img.width() != w:
                self._render(w)
            rows = self.flags.shape[1]
            for r in range(rows):
                p.drawImage(QRectF(0, 1 + 7 * r, w, 6), self._img, QRectF(0, r, w, 1))
        x = (self.cursor + 0.5) / self.n * self.width()
        p.setPen(QPen(QColor("#ffffff"), 1.5))
        p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        p.end()

    def resizeEvent(self, ev):
        self._img = None
        super().resizeEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.seek.emit(int(np.clip(ev.position().x() / max(self.width(), 1) * self.n, 0, self.n - 1)))

    def mouseMoveEvent(self, ev):
        if self.flags is None or not self.labels:
            return
        k = int(np.clip(ev.position().x() / max(self.width(), 1) * self.n, 0, self.n - 1))
        r = int(np.clip((ev.position().y() - 1) // 7, 0, self.flags.shape[1] - 1))
        from stereotrack.core.tracker import FLAG_NAMES
        code = int(self.flags[min(k, self.flags.shape[0] - 1), r])
        self.setToolTip(f"frame {k}  {self.labels[r] if r < len(self.labels) else ''}: "
                        f"{FLAG_NAMES[code] if code < len(FLAG_NAMES) else 'not previewed yet'}")


class Timeline(QWidget):
    """Frame slider + spin box + step buttons + flag strip. Emits frame_changed."""

    frame_changed = Signal(int)
    next_problem = Signal(int)   # direction +1 / -1

    SPEEDS = [("0.1×", 0.1), ("0.25×", 0.25), ("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0), ("4×", 4.0), ("Max", 0.0)]
    playing_changed = Signal(bool)

    def __init__(self, parent=None, show_problem_buttons=True, show_play=False):
        super().__init__(parent)
        self.n = 1
        self.fps = 30.0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        row = QHBoxLayout()
        self.play_btn = None
        if show_play:
            self.play_btn = QPushButton("▶  Play")
            self.play_btn.setToolTip("Play / pause (Space)")
            self.play_btn.setMinimumWidth(92)
            self.play_btn.clicked.connect(self.toggle_play)
            self.speed = QComboBox()
            for t, _ in self.SPEEDS:
                self.speed.addItem(t)
            self.speed.setCurrentIndex(3)
            self.speed.setToolTip("Playback speed. 1× = the video file's playback rate; Max = as fast as frames can be shown.")
            self.speed.currentIndexChanged.connect(self._restart_clock)
            self.loop = QCheckBox("Loop")
            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.PreciseTimer)
            self.timer.timeout.connect(self._tick)
            self._clock = QElapsedTimer()
            self._start_frame = 0
            row.addWidget(self.play_btn)
            row.addWidget(self.speed)
            row.addWidget(self.loop)
        self.b_prev10 = self._tb("⏮", "Back 10 frames (Shift+←)", lambda: self.step(-10))
        self.b_prev = self._tb("◀", "Previous frame (←)", lambda: self.step(-1))
        self.b_next = self._tb("▶", "Next frame (→)", lambda: self.step(1))
        self.b_next10 = self._tb("⏭", "Forward 10 frames (Shift+→)", lambda: self.step(10))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._slider)
        self.slider.sliderPressed.connect(self.pause)
        self.spin = QSpinBox()
        self.spin.setRange(0, 0)
        self.spin.setKeyboardTracking(False)
        self.spin.valueChanged.connect(self._spin)
        self.total = label("/ 0", dim=True, wrap=False)
        for w in (self.b_prev10, self.b_prev, self.b_next, self.b_next10):
            row.addWidget(w)
        row.addWidget(self.slider, 1)
        row.addWidget(label("frame", dim=True, wrap=False))
        row.addWidget(self.spin)
        row.addWidget(self.total)
        if show_problem_buttons:
            self.b_pp = button("◂ problem", tooltip="Previous flagged frame (Shift+N)", slot=lambda: self.next_problem.emit(-1))
            self.b_np = button("problem ▸", tooltip="Next flagged frame (N)", slot=lambda: self.next_problem.emit(1))
            row.addWidget(self.b_pp)
            row.addWidget(self.b_np)
        lay.addLayout(row)
        self.strip = FlagStrip()
        self.strip.seek.connect(self.set_frame)
        lay.addWidget(self.strip)
        self._block = False

    def _tb(self, text, tip, slot):
        b = QToolButton()
        b.setText(text)
        b.setToolTip(tip)
        b.clicked.connect(slot)
        return b

    def set_range(self, n_frames: int, start: int = 0):
        self.n = max(int(n_frames), 1)
        self._block = True
        self.slider.setRange(start, self.n - 1)
        self.spin.setRange(start, self.n - 1)
        self._block = False
        self.total.setText(f"/ {self.n - 1}")
        self.strip.n = self.n

    @property
    def frame(self) -> int:
        return self.spin.value()

    def set_frame(self, k: int, emit=True):
        k = int(np.clip(k, self.spin.minimum(), self.spin.maximum()))
        self._block = True
        self.slider.setValue(k)
        self.spin.setValue(k)
        self._block = False
        self.strip.set_cursor(k)
        if self.playing and not getattr(self, "_ticking", False):
            self._restart_clock()        # the user moved the frame while playing: continue from here
        if emit:
            self.frame_changed.emit(k)

    def step(self, d):
        self.set_frame(self.frame + d)

    # -- playback ------------------------------------------------------------------------
    @property
    def playing(self) -> bool:
        return self.play_btn is not None and self.timer.isActive()

    def set_fps(self, fps: float):
        self.fps = fps if fps and fps > 0 else 30.0

    def toggle_play(self):
        if self.play_btn is None:
            return
        if self.playing:
            self.pause()
        else:
            if self.frame >= self.spin.maximum():
                self.set_frame(self.spin.minimum())
            self._restart_clock()
            self.timer.start(1)
            self.play_btn.setText("❚❚  Pause")
            self.playing_changed.emit(True)

    def pause(self):
        if self.playing:
            self.timer.stop()
            self.play_btn.setText("▶  Play")
            self.playing_changed.emit(False)

    def _restart_clock(self):
        if self.play_btn is not None:
            self._clock.start()
            self._start_frame = self.frame

    def _tick(self):
        """Real-time playback: show the frame that should be on screen now. If
        drawing is slower than the video, frames are skipped to keep time
        (except at Max, which shows every frame as fast as possible)."""
        speed = self.SPEEDS[self.speed.currentIndex()][1]
        last = self.spin.maximum()
        if speed == 0:
            target = self.frame + 1
        else:
            target = self._start_frame + int(self._clock.elapsed() / 1000.0 * self.fps * speed)
            if target <= self.frame:
                return
        if target > last:
            if self.loop.isChecked():
                self._ticking = True
                self.set_frame(self.spin.minimum())
                self._ticking = False
                self._restart_clock()
                return
            self.set_frame(last)
            self.pause()
            return
        self._ticking = True
        try:
            self.set_frame(target)
        finally:
            self._ticking = False

    def _slider(self, v):
        if not self._block:
            self.set_frame(v)

    def _spin(self, v):
        if not self._block:
            self.set_frame(v)


def flag_rgb(code: int) -> str:
    return theme.FLAG_COLORS[code] if 0 <= code < len(theme.FLAG_COLORS) else theme.FG_DIM


class Pill(QLabel):
    """Small coloured status label."""

    def __init__(self, text="", level="info"):
        super().__init__(text)
        self.setWordWrap(True)
        self.set(text, level)

    def set(self, text, level="info"):
        col = {"ok": theme.OK, "info": theme.INFO, "warning": theme.WARN, "problem": theme.BAD}.get(level, theme.INFO)
        self.setText(text)
        self.setStyleSheet(f"QLabel {{ color: {col}; border: 1px solid {col}; border-radius: 9px; padding: 1px 8px; }}")


class ElidedLabel(QLabel):
    """One-line label for changing text that never asks for more width: text
    that does not fit is cut with '…' (full text in the tooltip). A plain
    QLabel would make Qt widen the whole window to fit its longest text."""

    def __init__(self, text="", dim=False, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        if dim:
            self.setProperty("dim", True)
        self.setText(text)

    def setText(self, text):
        self._full = text or ""
        self.setToolTip(self._full)
        self._elide()

    def text(self):
        return self._full

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def _elide(self):
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, max(self.width(), 0))
        QLabel.setText(self, shown)

    def minimumSizeHint(self):
        h = super().minimumSizeHint()
        h.setWidth(0)
        return h

    def sizeHint(self):
        h = super().sizeHint()
        h.setWidth(min(h.width(), 200))
        return h
