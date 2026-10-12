"""Application icon, drawn in code (two camera rays meeting at a target)."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap


def render(size: int) -> QPixmap:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s = size / 256
    g = QLinearGradient(0, 0, size, size)
    g.setColorAt(0, QColor("#1f3b4d"))
    g.setColorAt(1, QColor("#0d1b24"))
    path = QPainterPath()
    path.addRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 52 * s, 52 * s)
    p.fillPath(path, QBrush(g))
    target = QPointF(128 * s, 112 * s)
    for cx in (52, 204):
        cam = QPointF(cx * s, 206 * s)
        p.setPen(QPen(QColor("#4cc9f0"), 7 * s, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(cam, target)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#e6e8ec"))
        p.drawRoundedRect(QRectF((cx - 22) * s, 196 * s, 44 * s, 26 * s), 6 * s, 6 * s)
    p.setPen(QPen(QColor("#f72585"), 8 * s))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(target, 40 * s, 40 * s)
    p.setBrush(QColor("#f72585"))
    p.setPen(Qt.NoPen)
    p.drawEllipse(target, 14 * s, 14 * s)
    p.end()
    return pm


def app_icon() -> QIcon:
    ic = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(render(sz))
    return ic
