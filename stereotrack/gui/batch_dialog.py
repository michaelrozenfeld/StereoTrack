"""Batch tracking window: many videos (or video pairs) tracked with the
project's points, found automatically on each video's first frame."""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
                               QMessageBox, QProgressBar, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from stereotrack.core.batch import BatchItem, batch_dir, first_frame, locate, references, run_batch
from stereotrack.core.discfit import DISC_MIN_NCC, fit_disc

from . import theme
from .widgets import ElidedLabel, VideoView, banner, button, label
from .workers import Task

STATUS = {"pending": ("waiting", theme.FG_DIM), "found": ("points found", theme.OK), "review": ("needs review", theme.WARN),
          "tracked": ("tracked", theme.OK), "failed": ("failed", theme.BAD)}


class BatchDialog(QDialog):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.ctx = ctx
        self.project = ctx.project
        self.cams = self.project.camera_ids
        self.items: list[BatchItem] = []
        self.task: Task | None = None
        self.frames: dict[str, np.ndarray] = {}
        self.out_dir = ""
        self.setWindowTitle("Batch tracking")
        self.resize(1300, 820)
        lay = QVBoxLayout(self)
        two = len(self.cams) == 2
        lay.addWidget(banner(
            "Track many videos with this project's points and settings. The points placed in step 3 are the template: in "
            "each video they are found automatically on the first frame (anywhere in the image, as the same layout), then "
            "tracked from frame 0 to the end. Videos where the points are not found confidently are marked <b>needs review"
            "</b>: check them on the right (click to move a point) and accept, or leave them out."
            + (" <br>Two cameras: Camera 1 and Camera 2 videos are paired in sorted file-name order." if two else ""), "info"))
        top = QHBoxLayout()
        for c in self.cams:
            top.addWidget(button(f"Add Camera {c} videos…" if two else "Add videos…", primary=c == 1, icon="plus",
                                 slot=lambda _=False, c=c: self.add_videos(c)))
        top.addWidget(button("Remove selected", slot=self.remove_selected))
        top.addWidget(button("Clear", slot=self.clear))
        top.addStretch(1)
        lay.addLayout(top)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Video" + ("s (Camera 1 · Camera 2)" if two else ""), "Status", "Layout NCC",
                                              "Details"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 300)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.show_selected)
        split.addWidget(self.table)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 0, 0, 0)
        row = QHBoxLayout()
        self.cam_box = QComboBox()
        for c in self.cams:
            self.cam_box.addItem(f"Camera {c}", c)
        self.cam_box.setVisible(two)
        self.cam_box.currentIndexChanged.connect(self.show_selected)
        self.pt_box = QComboBox()
        self.pt_box.addItems(self.project.point_names)
        row.addWidget(self.cam_box)
        row.addWidget(label("Click moves", wrap=False))
        row.addWidget(self.pt_box)
        row.addStretch(1)
        self.accept_btn = button("Accept these points", slot=self.accept_points,
                                 tooltip="The points shown are right (after any corrections): track this video.")
        row.addWidget(self.accept_btn)
        rl.addLayout(row)
        self.view = VideoView()
        self.view.setMinimumHeight(420)
        self.view.clicked.connect(self.click)
        rl.addWidget(self.view, 1)
        self.sel_info = label("", dim=True)
        rl.addWidget(self.sel_info)
        split.addWidget(right)
        split.setSizes([620, 680])
        bottom = QHBoxLayout()
        self.find_btn = button("Find points", slot=self.find, tooltip="Find the points in every new video (no tracking yet).")
        self.track_btn = button("Track all", primary=True, icon="play", slot=self.track)
        self.with_review = QCheckBox("Also track videos that need review")
        self.cancel_btn = button("Cancel", danger=True, slot=self.cancel)
        self.cancel_btn.setEnabled(False)
        self.open_btn = button("Open batch folder", icon="folder", slot=self.open_folder)
        self.open_btn.setEnabled(False)
        for w in (self.find_btn, self.track_btn, self.with_review, self.cancel_btn):
            bottom.addWidget(w)
        bottom.addStretch(1)
        bottom.addWidget(self.open_btn)
        bottom.addWidget(button("Close", slot=self.reject))
        lay.addLayout(bottom)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        lay.addWidget(self.bar)
        self.msg = ElidedLabel("Add videos to start.", dim=True)
        lay.addWidget(self.msg)
        self._refresh()

    # -- list ----------------------------------------------------------------------------------
    def add_videos(self, cam):
        from stereotrack.core.video import VIDEO_FILTER
        files, _ = QFileDialog.getOpenFileNames(self, f"Camera {cam} videos", self.project.folder, VIDEO_FILTER)
        if not files:
            return
        files = sorted(files)
        if len(self.cams) == 1:
            self.items += [BatchItem([f]) for f in files]
        else:
            # pair in sorted order: fill the camera's slot of items that lack it, then add new items
            j = self.cams.index(cam)
            open_ = [it for it in self.items if not it.videos[j]]
            for f in files:
                if open_:
                    open_.pop(0).videos[j] = f
                else:
                    v = ["", ""]
                    v[j] = f
                    self.items.append(BatchItem(v))
        self._refresh()

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            del self.items[r]
        self._refresh()

    def clear(self):
        self.items = []
        self._refresh()

    def _complete(self):
        return [it for it in self.items if all(it.videos)]

    def _refresh(self):
        sel = self._selected()
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            names = " · ".join(os.path.basename(v) if v else "(missing)" for v in it.videos)
            text, color = STATUS.get(it.status, (it.status, theme.FG))
            if it.status == "tracked" and np.isfinite(it.tracked_pct):
                text += f" ({it.tracked_pct:.0f} %)"
            ncc = " · ".join(f"{f.layout_ncc:.2f}" for f in it.found.values()) if it.found else ""
            for c, v in enumerate((names, text, ncc, it.message)):
                cell = QTableWidgetItem(v)
                cell.setToolTip(v)
                if c == 1:
                    cell.setForeground(QColor(color))
                self.table.setItem(r, c, cell)
        busy = self.task is not None
        ready = bool(self._complete())
        self.find_btn.setEnabled(ready and not busy)
        self.track_btn.setEnabled(ready and not busy)
        self.cancel_btn.setEnabled(busy)
        if sel is not None and sel < len(self.items):
            self.table.selectRow(sel)
        n = {s: sum(it.status == s for it in self.items) for s in STATUS}
        if not busy and self.items:
            self.msg.setText(f"{len(self.items)} videos: {n['tracked']} tracked, {n['found']} ready, {n['review']} need review, "
                             f"{n['failed']} failed, {n['pending']} not searched yet.")

    def _selected(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        return min(rows) if rows else None

    # -- review ----------------------------------------------------------------------------------
    def _frame(self, path):
        if path not in self.frames:
            self.frames[path] = first_frame(path)
        return self.frames[path]

    def show_selected(self):
        r = self._selected()
        self.view.clear_overlay()
        if r is None or r >= len(self.items):
            self.view.set_frame(None)
            self.sel_info.setText("")
            self.accept_btn.setEnabled(False)
            return
        it = self.items[r]
        cam = self.cam_box.currentData()
        path = it.videos[self.cams.index(cam)]
        if not path:
            return
        try:
            self.view.set_frame(self._frame(path), fit=True)
        except Exception as e:  # noqa: BLE001
            self.sel_info.setText(f"Cannot read the video: {e}")
            return
        f = it.found.get(cam)
        if f is not None:
            for i, (name, pt) in enumerate(zip(self.project.point_names, self.project.points)):
                if np.all(np.isfinite(f.xy[i])):
                    self.view.add_circle(f.xy[i, 0], f.xy[i, 1], f.size_px[i] / 2, pt.color, 1.5)
                    self.view.add_cross(f.xy[i, 0], f.xy[i, 1], pt.color, 10)
                    self.view.add_text(f.xy[i, 0] + f.size_px[i] / 2 + 3, f.xy[i, 1], f"{name} {f.point_ncc[i]:.2f}", pt.color)
        self.sel_info.setText(it.message if it.found else "Points not searched yet: press Find points.")
        self.accept_btn.setEnabled(bool(it.found) and it.status in ("review", "found") and self.task is None)

    def click(self, x, y):
        r = self._selected()
        if r is None or self.task is not None:
            return
        it = self.items[r]
        cam = self.cam_box.currentData()
        f = it.found.get(cam)
        if f is None:
            return
        i = self.pt_box.currentIndex()
        xy = np.array([x, y])
        pc = self.project.points[i].cam(cam)
        if pc.type == "marker":
            dxy, d, score = fit_disc(self._frame(it.videos[self.cams.index(cam)]), xy, f.size_px[i])
            if score >= DISC_MIN_NCC:
                xy, f.size_px[i] = dxy, d
        f.xy[i] = xy
        it.status, it.message = "review", "corrected by hand: press Accept these points"
        if i + 1 < self.pt_box.count():
            self.pt_box.setCurrentIndex(i + 1)
        self._refresh()
        self.show_selected()

    def accept_points(self):
        r = self._selected()
        if r is None:
            return
        it = self.items[r]
        it.status, it.message = "found", "checked by hand"
        self._refresh()

    # -- work ----------------------------------------------------------------------------------
    def _start(self, fn, name):
        self.task = Task(fn, name=name)
        self.task.progressed.connect(self._progress)
        self.task.succeeded.connect(self._done)
        self.task.failed.connect(self._failed)
        self.task.start()
        self._refresh()

    def find(self):
        items = [it for it in self._complete() if it.status == "pending"]
        if not items:
            return
        project = self.project

        def fn(progress, cancel):
            refs = references(project)
            for k, it in enumerate(items):
                if cancel.is_set():
                    break
                progress(k / len(items), f"Finding points: {it.label}")
                locate(project, it, refs)
            progress(1.0, "Points found")
        self._start(fn, "batch point finding")

    def track(self):
        p = self.project
        if not p.path and not self.ctx.save_project_as():
            return
        self.ctx.save_project()
        items = self._complete()
        if not self.out_dir or not os.path.isdir(self.out_dir):
            os.makedirs(p.runs_dir, exist_ok=True)
            self.out_dir = batch_dir(p)
        self.open_btn.setEnabled(True)
        out, review = self.out_dir, self.with_review.isChecked()
        self._start(lambda prog, cancel: run_batch(p, items, out, prog, cancel, track_review=review), "batch tracking")

    def _progress(self, f, m):
        self.bar.setValue(int(1000 * f))
        self.msg.setText(m)
        self._refresh()

    def _finish(self):
        self.task = None
        for it in self.items:
            if it.status == "tracked" and it.run_dir and it.run_dir not in self.project.runs:
                self.project.runs.append(it.run_dir)
                self.ctx.mark_dirty()
        self._refresh()
        self.show_selected()

    def _done(self, _):
        self._finish()
        self.bar.setValue(1000)

    def _failed(self, msg, tb):
        self._finish()
        if msg != "Cancelled.":
            self.ctx.error("Batch stopped", msg, tb)
        else:
            self.msg.setText("Stopped. Videos already tracked are kept; Track all continues with the rest.")

    def cancel(self):
        if self.task is not None:
            self.task.cancel()
            self.msg.setText("Stopping after the current video…")

    def open_folder(self):
        if self.out_dir:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.out_dir))

    def reject(self):
        """Close (button, Esc or the window's X): a running batch is stopped first."""
        if self.task is not None:
            if QMessageBox.question(self, "Batch running", "Stop the batch and close?") != QMessageBox.Yes:
                return
            self.task.cancel()
            self.task.wait(10000)
        if self.project.dirty and self.ctx.project is self.project:
            self.ctx.save_project()
        super().reject()

    def closeEvent(self, ev):
        ev.ignore()
        self.reject()
