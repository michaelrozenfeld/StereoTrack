"""Shared widgets: zoomable video view with overlays, flag strip, timeline,
collapsible Advanced section, cards and small helpers."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGraphicsEllipseItem, QGraphicsRectItem,
                               QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from . import theme

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True, background=theme.BG, foreground=theme.FG_DIM)


def label(text="", dim=False, h1=False, h2=False, wrap=True, rich=False, eyebrow=False, caption=False) -> QLabel:
    lab = QLabel(text)
    lab.setWordWrap(wrap)
    if rich:
        lab.setTextFormat(Qt.RichText)
        lab.setOpenExternalLinks(True)
    for name, on in (("dim", dim), ("h1", h1), ("h2", h2), ("eyebrow", eyebrow), ("caption", caption)):
        if on:
            lab.setProperty(name, True)
    return lab


def button(text, primary=False, danger=False, tooltip="", slot=None, icon=None, ghost=False, big=False) -> QPushButton:
    """Push button, optionally with a line icon (see icons.py)."""
    b = QPushButton(text)
    for name, on in (("primary", primary), ("danger", danger), ("ghost", ghost), ("big", big)):
        if on:
            b.setProperty(name, True)
    if icon:
        from .icons import ICON_SIZE
        from .icons import icon as mk
        col = "#ffffff" if primary else (theme.BAD if danger else theme.FG)
        b.setIcon(mk(icon, col, disabled="#6f7f99" if primary else theme.FG_FAINT))
        b.setIconSize(ICON_SIZE)
    if tooltip:
        b.setToolTip(tooltip)
    if slot:
        b.clicked.connect(slot)
    b.setCursor(Qt.PointingHandCursor)
    return b


def icon_button(name, tooltip="", slot=None, checkable=False, size=30, round_=False, color=None) -> QToolButton:
    from .icons import icon as mk
    b = QToolButton()
    b.setIcon(mk(name, color or ("#ffffff" if round_ else theme.FG_DIM), active=theme.ACCENT if checkable else None))
    b.setIconSize(QSize(15, 15) if round_ else QSize(16, 16))
    b.setFixedSize(size, size)
    b.setToolTip(tooltip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    if round_:
        b.setProperty("round", True)
    if slot:
        b.clicked.connect(slot)
    return b


def hline() -> QFrame:
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet(f"background: {theme.BORDER}; border: none;")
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
    """Rounded surface with an optional title row (icon, title, subtitle and
    widgets on the right via add_action). Content goes into .lay."""

    def __init__(self, title: str = "", parent=None, subtitle: str = "", icon: str | None = None):
        super().__init__(parent)
        self.setProperty("card", True)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(18, 16, 18, 16)
        self.lay.setSpacing(10)
        self.head = None
        self.title_label = None
        if title:
            self.head = QHBoxLayout()
            self.head.setSpacing(10)
            if icon:
                from .icons import pixmap
                ic = QLabel()
                ic.setPixmap(pixmap(icon, theme.ACCENT, 18))
                ic.setContentsMargins(0, 2, 0, 0)
                self.head.addWidget(ic, 0, Qt.AlignTop)
            col = QVBoxLayout()
            col.setSpacing(2)
            self.title_label = label(title, h2=True)
            col.addWidget(self.title_label)
            if subtitle:
                col.addWidget(label(subtitle, dim=True))
            self.head.addLayout(col, 1)
            self.lay.addLayout(self.head)

    def add_action(self, w):
        """Widget on the right of the title row."""
        if self.head is not None:
            self.head.addWidget(w, 0, Qt.AlignTop)
        return w


class Collapsible(QWidget):
    """'Advanced' section: hidden until clicked, remembers nothing."""

    toggled = Signal(bool)

    def __init__(self, title="Advanced", parent=None, expanded=False):
        super().__init__(parent)
        self._title = title
        self.btn = QToolButton()
        self.btn.setCheckable(True)
        self.btn.setChecked(expanded)
        self.btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn.setCursor(Qt.PointingHandCursor)
        self.btn.setStyleSheet(f"QToolButton {{ color: {theme.FG_DIM}; font-weight: 600; padding: 4px 8px 4px 0; }}"
                               f"QToolButton:hover {{ color: {theme.FG}; background: transparent; }}"
                               f"QToolButton:checked {{ color: {theme.FG}; background: transparent; border-color: transparent; }}")
        self.btn.clicked.connect(self._toggle)
        self.body = QFrame()
        self.body.setObjectName("collapsibleBody")
        self.body.setStyleSheet(f"QFrame#collapsibleBody {{ border: none; border-left: 2px solid {theme.BORDER2}; }}")
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(14, 4, 0, 4)
        self.body_lay.setSpacing(8)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(self.btn, 0, Qt.AlignLeft)
        lay.addWidget(self.body)
        self._toggle(expanded)

    def _toggle(self, on):
        from .icons import icon
        self.btn.setText(self._title)
        self.btn.setIcon(icon("chev_down" if on else "chev_right", theme.FG if on else theme.FG_DIM))
        self.btn.setIconSize(QSize(14, 14))
        self.body.setVisible(bool(on))
        self.toggled.emit(bool(on))

    def add(self, w):
        self.body_lay.addWidget(w)
        return w


def banner(text: str, kind: str = "info", rich: bool = True) -> QLabel:
    """Tinted message strip (info / warn / ok / bad) with an accent bar."""
    lab = label(text, rich=rich)
    set_banner(lab, None, kind)
    return lab


def set_banner(lab: QLabel, text: str | None = None, kind: str = "info"):
    col, soft = theme.SOFT.get(kind, theme.SOFT["info"])
    if text is not None:
        lab.setText(text)
    lab.setStyleSheet(f"QLabel {{ background: {soft}; border: none; border-left: 3px solid {col}; "
                      f"border-radius: 8px; padding: 9px 12px; color: {theme.FG}; }}")


class PageHeader(QWidget):
    """'STEP 4 OF 7' eyebrow, page title and an optional explanation. Extra
    widgets go on the right with add()."""

    def __init__(self, step: int | None, title: str, subtitle: str = "", total: int = 7, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        col = QVBoxLayout()
        col.setSpacing(1)
        if step:
            col.addWidget(label(f"STEP {step} OF {total}", eyebrow=True, wrap=False))
        self.title = label(title, h1=True, wrap=False)
        col.addWidget(self.title)
        self.subtitle = None
        if subtitle:
            self.subtitle = label(subtitle, dim=True)
            col.addSpacing(3)
            col.addWidget(self.subtitle)
        h.addLayout(col, 1)
        self.right = QHBoxLayout()
        self.right.setSpacing(8)
        h.addLayout(self.right)

    def add(self, w):
        self.right.addWidget(w, 0, Qt.AlignBottom)
        return w


class StatTile(QFrame):
    """A number with a caption, for summaries."""

    def __init__(self, caption: str, value: str = "–", sub: str = "", parent=None):
        super().__init__(parent)
        self.setProperty("tile", True)
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 10, 14, 11)
        v.setSpacing(3)
        self.cap = label(caption.upper(), caption=True, wrap=False)
        self.val = QLabel(value)
        self.val.setStyleSheet("font-size: 15pt; font-weight: 600;")
        self.sub = label(sub, dim=True)
        v.addWidget(self.cap)
        v.addWidget(self.val)
        v.addWidget(self.sub)
        self.sub.setVisible(bool(sub))

    def set(self, value: str, sub: str | None = None, color: str | None = None):
        self.val.setText(value)
        self.val.setStyleSheet(f"font-size: 15pt; font-weight: 600; color: {color or theme.FG};")
        if sub is not None:
            self.sub.setText(sub)
            self.sub.setVisible(bool(sub))


def app_settings():
    """The app's QSettings. STEREOTRACK_SETTINGS_DIR (used by the tests)
    points it at an INI file instead of the user's registry."""
    import os
    from PySide6.QtCore import QSettings
    d = os.environ.get("STEREOTRACK_SETTINGS_DIR")
    if d:
        return QSettings(os.path.join(d, "StereoTrack.ini"), QSettings.IniFormat)
    return QSettings("LE-RRO", "StereoTrack")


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
    v = app_settings().value("gpu_video", True)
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
    """Transport bar: play/pause, frame stepping, slider, frame number and
    time, previous/next flagged frame, and the flag strip. Emits frame_changed."""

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
        lay.setSpacing(6)
        self.strip = FlagStrip()
        self.strip.seek.connect(self.set_frame)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.play_btn = None
        self.b_prev10 = icon_button("prev10", "Back 10 frames (Shift+←)", lambda: self.step(-10))
        self.b_prev = icon_button("prev", "Previous frame (←)", lambda: self.step(-1))
        self.b_next = icon_button("next", "Next frame (→)", lambda: self.step(1))
        self.b_next10 = icon_button("next10", "Forward 10 frames (Shift+→)", lambda: self.step(10))
        row.addWidget(self.b_prev10)
        row.addWidget(self.b_prev)
        if show_play:
            self.play_btn = icon_button("play", "Play / pause (Space)", self.toggle_play, size=34, round_=True)
            row.addWidget(self.play_btn)
        row.addWidget(self.b_next)
        row.addWidget(self.b_next10)
        row.addSpacing(6)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._slider)
        self.slider.sliderPressed.connect(self.pause)
        self.slider.setCursor(Qt.PointingHandCursor)
        row.addWidget(self.slider, 1)
        row.addSpacing(6)
        self.spin = QSpinBox()
        self.spin.setRange(0, 0)
        self.spin.setKeyboardTracking(False)
        self.spin.valueChanged.connect(self._spin)
        self.spin.setToolTip("Frame number (frame 0 is the first frame)")
        self.spin.setFixedWidth(84)
        self.total = label("/ 0", dim=True, wrap=False)
        self.time = label("", dim=True, wrap=False)
        self.time.setToolTip("Time in the video (frame ÷ playback rate)")
        self.time.setMinimumWidth(64)
        row.addWidget(self.spin)
        row.addWidget(self.total)
        row.addSpacing(4)
        row.addWidget(self.time)
        if show_play:
            self.speed = QComboBox()
            for t, _ in self.SPEEDS:
                self.speed.addItem(t)
            self.speed.setCurrentIndex(3)
            self.speed.setToolTip("Playback speed. 1× = the video file's playback rate; Max = as fast as frames can be shown.")
            self.speed.currentIndexChanged.connect(self._restart_clock)
            self.loop = icon_button("loop", "Loop playback", checkable=True)
            self.timer = QTimer(self)
            self.timer.setTimerType(Qt.PreciseTimer)
            self.timer.timeout.connect(self._tick)
            self._clock = QElapsedTimer()
            self._start_frame = 0
            row.addSpacing(4)
            row.addWidget(self.speed)
            row.addWidget(self.loop)
        if show_problem_buttons:
            sep = QFrame()
            sep.setFixedSize(1, 20)
            sep.setStyleSheet(f"background: {theme.BORDER2};")
            row.addSpacing(4)
            row.addWidget(sep)
            row.addSpacing(4)
            self.b_pp = icon_button("flag_prev", "Previous flagged frame (Shift+N)", lambda: self.next_problem.emit(-1),
                                    color=theme.WARN)
            self.b_np = icon_button("flag_next", "Next flagged frame (N)", lambda: self.next_problem.emit(1),
                                    color=theme.WARN)
            row.addWidget(self.b_pp)
            row.addWidget(self.b_np)
        lay.addWidget(self.strip)
        lay.addLayout(row)
        self._block = False

    def _set_play_icon(self, playing: bool):
        from .icons import icon
        self.play_btn.setIcon(icon("pause" if playing else "play", "#ffffff"))

    def _update_time(self, k: int):
        t = k / self.fps if self.fps else 0.0
        m, s = divmod(t, 60.0)
        self.time.setText(f"{int(m):d}:{s:05.2f}")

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
        self._update_time(k)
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
        self._update_time(self.frame)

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
            self._set_play_icon(True)
            self.playing_changed.emit(True)

    def pause(self):
        if self.playing:
            self.timer.stop()
            self._set_play_icon(False)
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
        col, soft = theme.SOFT.get(level, theme.SOFT["info"])
        self.setText(text)
        self.setStyleSheet(f"QLabel {{ color: {col}; background: {soft}; border: none; border-radius: 8px; "
                           f"padding: 5px 10px; }}")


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
