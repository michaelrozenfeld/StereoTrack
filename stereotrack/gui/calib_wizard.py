"""Stereo calibration wizard: sources and board → detection → result."""
from __future__ import annotations

import os

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QListWidget,
                               QListWidgetItem, QPlainTextEdit, QProgressBar, QStackedWidget, QVBoxLayout, QWidget)

from stereotrack.core.calibrate import DICTIONARIES, MODELS, BoardSpec, Detector, calibrate, list_sources, load_gray

from .widgets import Card, Collapsible, button, dspin, ispin, label
from .workers import Task


class CalibrationWizard(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Stereo calibration wizard")
        self.resize(1100, 760)
        self.result_calibration = None
        self.dets = ([], [])
        self.labels = []
        self.size = None
        lay = QVBoxLayout(self)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self._page_inputs()
        self._page_detect()
        self._page_result()
        nav = QHBoxLayout()
        self.back = button("Back", icon="back", slot=self._back)
        self.next = button("Detect boards →", primary=True, slot=self._next)
        nav.addWidget(self.back)
        nav.addStretch(1)
        nav.addWidget(button("Close", slot=self.reject))
        nav.addWidget(self.next)
        lay.addLayout(nav)
        self._update_nav()

    # -- page 1 ------------------------------------------------------------------------------
    def _page_inputs(self):
        w = QWidget()
        l = QVBoxLayout(w)
        l.addWidget(label("1  Images of a calibration board", h2=True))
        l.addWidget(label("Film or photograph a flat calibration board with both cameras at the same time, in 15–50 "
                          "positions that cover the whole working volume and tilt the board in different directions. Give "
                          "either a folder of images per camera (pairs matched by sorted file name) or one video per camera "
                          "(frames taken every N frames; frame k of one video must match frame k of the other).", dim=True))
        c = Card("Sources")
        f = QFormLayout()
        self.src = [QLineEdit(), QLineEdit()]
        for i in range(2):
            row = QHBoxLayout()
            row.addWidget(self.src[i], 1)
            row.addWidget(button("Folder…", slot=lambda _=False, i=i: self._pick(i, True)))
            row.addWidget(button("Video…", slot=lambda _=False, i=i: self._pick(i, False)))
            ww = QWidget()
            ww.setLayout(row)
            f.addRow(f"Camera {i + 1}", ww)
        self.every = ispin(10, 1, 10000, 1, " frames", "For videos: use every Nth frame.")
        f.addRow("From videos, use every", self.every)
        c.lay.addLayout(f)
        l.addWidget(c)
        b = Card("Board")
        f2 = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItems(["Checkerboard", "ChArUco"])
        self.kind.currentIndexChanged.connect(self._kind)
        self.cols = ispin(9, 2, 100, 1)
        self.rows = ispin(6, 2, 100, 1)
        self.square = dspin(3.0, 0.001, 10000, 0.5, 4)
        self.marker = dspin(2.0, 0.001, 10000, 0.5, 4)
        self.dict = QComboBox()
        self.dict.addItems(DICTIONARIES)
        self.dict.setCurrentText("DICT_4X4_1000")
        self.units = QLineEdit("mm")
        self.cols_lbl, self.rows_lbl = label(""), label("")
        f2.addRow("Type", self.kind)
        f2.addRow(self.cols_lbl, self.cols)
        f2.addRow(self.rows_lbl, self.rows)
        f2.addRow("Square size", self.square)
        self.marker_row = ("Marker size", self.marker)
        f2.addRow("Marker size (ChArUco)", self.marker)
        f2.addRow("Dictionary (ChArUco)", self.dict)
        f2.addRow("Units", self.units)
        b.lay.addLayout(f2)
        adv = Collapsible("Advanced")
        f3 = QFormLayout()
        w3 = QWidget()
        w3.setLayout(f3)
        self.model = QComboBox()
        self.model.addItems(list(MODELS))
        f3.addRow("Lens distortion model", self.model)
        adv.add(w3)
        b.lay.addWidget(adv)
        l.addWidget(b)
        l.addStretch(1)
        self.stack.addWidget(w)
        self._kind()

    def _kind(self):
        ch = self.kind.currentIndex() == 1
        self.cols_lbl.setText("Squares across" if ch else "Inner corners across")
        self.rows_lbl.setText("Squares down" if ch else "Inner corners down")
        self.marker.setEnabled(ch)
        self.dict.setEnabled(ch)
        if ch and self.cols.value() == 9 and self.rows.value() == 6:
            self.cols.setValue(6)
            self.rows.setValue(6)

    def _pick(self, i, folder):
        if folder:
            d = QFileDialog.getExistingDirectory(self, f"Camera {i + 1} images")
            if d:
                self.src[i].setText(d)
        else:
            from stereotrack.core.video import VIDEO_FILTER
            f, _ = QFileDialog.getOpenFileName(self, f"Camera {i + 1} video", "", VIDEO_FILTER)
            if f:
                self.src[i].setText(f)

    def spec(self) -> BoardSpec:
        return BoardSpec(kind="charuco" if self.kind.currentIndex() == 1 else "checkerboard", cols=self.cols.value(),
                         rows=self.rows.value(), square=self.square.value(), marker=self.marker.value(),
                         dictionary=self.dict.currentText(), units=self.units.text().strip() or "mm")

    # -- page 2 ------------------------------------------------------------------------------
    def _page_detect(self):
        w = QWidget()
        l = QVBoxLayout(w)
        l.addWidget(label("2  Board detection", h2=True))
        self.det_bar = QProgressBar()
        self.det_bar.setRange(0, 1000)
        l.addWidget(self.det_bar)
        row = QHBoxLayout()
        self.det_list = QListWidget()
        self.det_list.setMaximumWidth(330)
        self.det_list.currentRowChanged.connect(self._preview)
        row.addWidget(self.det_list)
        self.prev = [label(""), label("")]
        for p in self.prev:
            p.setAlignment(Qt.AlignCenter)
            p.setMinimumSize(320, 240)
            row.addWidget(p, 1)
        l.addLayout(row, 1)
        self.det_info = label("", dim=True)
        l.addWidget(self.det_info)
        self.stack.addWidget(w)

    def _run_detection(self):
        paths = [s.text().strip() for s in self.src]
        if not all(paths) or not all(os.path.exists(p) for p in paths):
            self.parent().error("Calibration", "Choose an existing folder or video for both cameras.") if self.parent() else None
            return False
        spec = self.spec()
        every = self.every.value()

        def fn(progress, cancel):
            s1, s2 = list_sources(paths[0], every), list_sources(paths[1], every)
            n = min(len(s1), len(s2))
            if n == 0:
                raise ValueError("No images found.")
            det = Detector(spec)
            d1, d2, labels, size = [], [], [], [None, None]
            for k in range(n):
                if cancel.is_set():
                    break
                g1, g2 = load_gray(paths[0], s1[k][1]), load_gray(paths[1], s2[k][1])
                if g1 is None or g2 is None:
                    continue
                if size[0] is None:
                    size = [g1.shape[:2], g2.shape[:2]]
                elif (g1.shape[:2], g2.shape[:2]) != tuple(size):
                    raise ValueError(f"Images differ in size within a camera ({s1[k][0]}): each camera's images "
                                     "must all have the same size.")
                d1.append(det.detect(g1))
                d2.append(det.detect(g2))
                labels.append((s1[k][0], s2[k][0], s1[k][1], s2[k][1]))
                progress((k + 1) / n, f"pair {k + 1} of {n}")
            return d1, d2, labels, size, paths
        self.det_list.clear()
        self.task = Task(fn, name="calibration board detection")
        self.task.progressed.connect(lambda f, m: (self.det_bar.setValue(int(1000 * f)), self.det_bar.setFormat(m)))
        self.task.succeeded.connect(self._det_done)
        self.task.failed.connect(lambda m, tb: self.det_info.setText(f"⚠ {m}"))
        self.next.setEnabled(False)
        self.task.start()
        return True

    def _det_done(self, res):
        d1, d2, labels, size, paths = res
        self.dets, self.labels, self.size, self.paths = (d1, d2), labels, size, paths
        for a, b, lab in zip(d1, d2, labels):
            it = QListWidgetItem(f"{'✓' if a.ok else '✗'} {'✓' if b.ok else '✗'}   {lab[0]}")
            self.det_list.addItem(it)
        both = sum(a.ok and b.ok for a, b in zip(d1, d2))
        self.det_info.setText(f"Board found in Camera 1: {sum(a.ok for a in d1)} / {len(d1)}, Camera 2: {sum(b.ok for b in d2)} / "
                              f"{len(d2)}, both: {both}. At least 3 pairs are needed; 15+ spread over the volume is better.")
        self.next.setEnabled(both >= 3)
        if labels:
            self.det_list.setCurrentRow(0)

    def _preview(self, i):
        if not (0 <= i < len(self.labels)):
            return
        for c in range(2):
            g = load_gray(self.paths[c], self.labels[i][2 + c])
            if g is None:
                continue
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            d = self.dets[c][i]
            if d.ok:
                for (x, y) in d.img:
                    cv2.circle(img, (int(round(x)), int(round(y))), max(2, img.shape[1] // 300), (0, 255, 0), -1)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.prev[c].setPixmap(QPixmap.fromImage(q).scaled(self.prev[c].width(), self.prev[c].height(),
                                                              Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # -- page 3 ------------------------------------------------------------------------------
    def _page_result(self):
        w = QWidget()
        l = QVBoxLayout(w)
        l.addWidget(label("3  Calibration result", h2=True))
        self.res_text = QPlainTextEdit()
        self.res_text.setReadOnly(True)
        l.addWidget(self.res_text, 1)
        l.addWidget(label("Good calibrations have reprojection errors well under 1 px. A view with a much larger error than "
                          "the others is usually a blurred or misdetected board; remove it and calibrate again.", dim=True))
        row = QHBoxLayout()
        self.save_btn = button("Save calibration (.json)…", slot=self._save)
        row.addWidget(self.save_btn)
        row.addStretch(1)
        l.addLayout(row)
        self.stack.addWidget(w)

    def _calibrate(self):
        try:
            cal, rep = calibrate(self.dets[0], self.dets[1], self.size[0], self.model.currentText(), self.spec(),
                                 source="", image_size2=self.size[1])
        except Exception as e:  # noqa: BLE001
            self.res_text.setPlainText(f"Calibration failed: {e}")
            return
        self.result_calibration = cal
        lines = [rep.text(cal.units), "",
                 f"Camera 1 focal length {cal.cam1.K[0, 0]:.1f} px, principal point ({cal.cam1.K[0, 2]:.1f}, {cal.cam1.K[1, 2]:.1f})",
                 f"Camera 2 focal length {cal.cam2.K[0, 0]:.1f} px, principal point ({cal.cam2.K[0, 2]:.1f}, {cal.cam2.K[1, 2]:.1f})",
                 f"Distortion Cam1 k={np.round(cal.cam1.radial, 5).tolist()} p={np.round(cal.cam1.tangential, 5).tolist()}",
                 f"Distortion Cam2 k={np.round(cal.cam2.radial, 5).tolist()} p={np.round(cal.cam2.tangential, 5).tolist()}",
                 "", "Per-pair mean error (px), Camera 1 / Camera 2 (– = not used: the board was not found in both):"]
        err = {k: (a, b) for k, a, b in zip(rep.pairs, rep.per_view1, rep.per_view2)}
        for k, lab in enumerate(self.labels):
            a, b = (f"{v:.3f}" for v in err[k]) if k in err else ("  –  ", "  –  ")
            lines.append(f"  {lab[0]:<30} {a:>7}  {b:>7}")
        self.res_text.setPlainText("\n".join(lines))

    def _save(self):
        if self.result_calibration is None:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Save calibration", "stereo_calibration.json", "JSON (*.json)")
        if f:
            self.result_calibration.source = f
            self.result_calibration.save_json(f)

    # -- navigation ------------------------------------------------------------------------
    def _update_nav(self):
        i = self.stack.currentIndex()
        self.back.setEnabled(i > 0)
        self.next.setText(["Detect boards →", "Calibrate →", "Use this calibration"][i])

    def _back(self):
        self.stack.setCurrentIndex(max(0, self.stack.currentIndex() - 1))
        self.next.setEnabled(True)
        self._update_nav()

    def _next(self):
        i = self.stack.currentIndex()
        if i == 0:
            if self._run_detection():
                self.stack.setCurrentIndex(1)
        elif i == 1:
            self.stack.setCurrentIndex(2)
            self._calibrate()
        else:
            if self.result_calibration is not None:
                if not self.result_calibration.source:
                    self._save()
                self.accept()
        self._update_nav()
