"""Batch tracking page: many videos (or video pairs) tracked with the
project's points, found automatically on each video's first frame. The batch
is saved in its folder (core/batch.py) and runs in the background, so the
other pages stay usable and a closed batch can be continued."""
from __future__ import annotations

import copy
import os
import time

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QProgressBar, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from stereotrack.core.batch import (Batch, BatchItem, add_folders, add_videos, batch_dir, default_workers, first_frame, item_project,
                                    list_batches, repair, work)
from stereotrack.core.discfit import DISC_MIN_NCC, fit_disc

from .. import theme
from ..main_window import Page
from ..widgets import ElidedLabel, PageHeader, VideoView, banner, button, label
from ..workers import Task

def _spin(lo, special, tip, slot):
    """A frame number; its lowest value reads `special` (e.g. "end")."""
    b = QSpinBox()
    b.setRange(lo, 10 ** 7)
    b.setSpecialValueText(special)
    b.setKeyboardTracking(False)                 # changed once, on Enter or leaving the box: each change searches again
    b.setToolTip(tip)
    b.setMaximumWidth(100)
    b.valueChanged.connect(slot)
    return b


QUALITY = {"ok": ("good", theme.OK), "info": ("good (notes)", theme.OK), "warning": ("check", theme.WARN),
           "problem": ("poor", theme.BAD)}
STATUS = {"pending": ("waiting", theme.FG_DIM), "found": ("points found", theme.OK), "review": ("needs review", theme.WARN),
          "tracking": ("tracking…", theme.ACCENT), "tracked": ("tracked", theme.OK), "failed": ("failed", theme.BAD)}


class BatchPage(Page):
    key = "batch"

    def __init__(self, ctx):
        super().__init__(ctx)
        self.batch: Batch | None = None
        self._owner = None                      # the project the batch belongs to
        self.task: Task | None = None
        self.frames: dict[tuple[str, int], np.ndarray] = {}
        self._last = 0.0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(36, 28, 36, 20)
        lay.setSpacing(12)
        head = PageHeader(None, "Batch tracking", "Track many videos of the same setup with this project's points and "
                          "settings. The points placed in step 3 are the template: in each video they are found on the "
                          "first frame as soon as the videos are added (anywhere in the image, as the same layout). "
                          "Videos where they are not found confidently are marked <b>needs review</b>: check them on the "
                          "right and accept, or remove them. Start tracking tracks the rest to the end. The batch is "
                          "saved as you go and keeps running while you use the other steps; double-click a tracked "
                          "video to see it in Results.")
        self.batch_box = QComboBox()
        self.batch_box.setMinimumWidth(240)
        self.batch_box.setToolTip("Batches of this project (each in runs/Batch_<date>)")
        self.batch_box.activated.connect(self._pick_batch)
        head.add(self.batch_box)
        self.new_btn = button("New batch", icon="plus", slot=self.new_batch)
        head.add(self.new_btn)
        lay.addWidget(head)
        self.problems = banner("", "warn")
        self.problems.setVisible(False)
        lay.addWidget(self.problems)
        top = QHBoxLayout()
        self.add_btns = []
        for c in (1, 2):
            b = button("", primary=c == 1, icon="plus", slot=lambda _=False, c=c: self.add_videos(c))
            self.add_btns.append(b)
            top.addWidget(b)
        self.folders_btn = button("Add folders…", icon="plus", slot=self.pick_folders,
                                  tooltip="One folder per trial, holding its videos (Camera 1's first in sorted order). "
                                          "Pick the folder that holds the trial folders to add them all, or drag "
                                          "trial folders from Explorer onto this page.")
        top.addWidget(self.folders_btn)
        self.setAcceptDrops(True)
        self.remove_btn = button("Remove selected", slot=self.remove_selected)
        top.addWidget(self.remove_btn)
        self.pair_note = label("", dim=True, wrap=False)
        top.addWidget(self.pair_note)
        top.addStretch(1)
        top.addWidget(label("Frames", wrap=False))
        tip = ("Frame range of every video (0-based; a video can have its own, on the right). The points are searched "
               "on the first frame, else on a few later ones, and tracked from where they are found.")
        self.start_box = _spin(0, "", tip, self._batch_range)
        self.end_box = _spin(0, "end", tip, self._batch_range)
        for w in (self.start_box, label("to", wrap=False), self.end_box):
            top.addWidget(w)
        lay.addLayout(top)
        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)
        self.table = QTableWidget(0, 5)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(self.open_result)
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
        self.cam_box.currentIndexChanged.connect(self.show_selected)
        self.pt_box = QComboBox()
        self.pt_box.currentIndexChanged.connect(self.show_selected)
        row.addWidget(self.cam_box)
        row.addWidget(label("Point", wrap=False))
        row.addWidget(self.pt_box)
        self.pair_label = label("paired with", wrap=False)
        self.pair_box = QComboBox()
        self.pair_box.setToolTip("Pair this video with another one of the second camera (the two swap partners)")
        self.pair_box.activated.connect(self.pair_again)
        row.addWidget(self.pair_label)
        row.addWidget(self.pair_box)
        row.addStretch(1)
        self.accept_btn = button("Accept these points", slot=self.accept_points,
                                 tooltip="The points shown are right (after any corrections): track this video.")
        row.addWidget(self.accept_btn)
        rl.addLayout(row)
        self.view = VideoView()
        self.view.setMinimumHeight(240)
        self.view.clicked.connect(self.click)
        rl.addWidget(self.view, 1)
        rl.addWidget(label("Click a point to pick it, then click where it belongs. Wheel = zoom · right-drag = pan.",
                           dim=True))
        row2 = QHBoxLayout()
        row2.addWidget(label("This video's frames", wrap=False))
        tip = "Frames of this video only; \"batch\" = the batch's range (top right)."
        self.own_start = _spin(-1, "batch", tip, self._own_range)
        self.own_end = _spin(0, "end", tip, self._own_range)
        for w in (self.own_start, label("to", wrap=False), self.own_end):
            row2.addWidget(w)
        row2.addStretch(1)
        rl.addLayout(row2)
        self.sel_info = label("", dim=True)
        rl.addWidget(self.sel_info)
        split.addWidget(right)
        split.setSizes([620, 680])
        bottom = QHBoxLayout()
        self.track_btn = button("Start tracking", primary=True, icon="play", slot=self.track,
                                tooltip="Track every video whose points are found (videos still being searched follow).")
        self.with_review = QCheckBox("Also track those needing review")
        self.with_review.toggled.connect(self._review_toggled)
        self.cancel_btn = button("Stop", danger=True, icon="stop", slot=self.cancel)
        self.open_btn = button("Open batch folder", icon="folder", slot=self.open_folder)
        self.project_btn = button("Open as project", slot=self.open_as_project,
                                  tooltip="Open the selected video as a project of its own (its points and run), "
                                          "e.g. to tune and track it again by hand. Saved next to its run.")
        self.workers = QSpinBox()
        self.workers.setRange(1, max(1, os.cpu_count() or 1))
        self.workers.setPrefix("Videos at once: ")
        self.workers.setMaximumWidth(200)
        self.workers.setToolTip("Videos tracked at the same time, each in its own process. More is faster until the "
                                "processor or the memory is full (each video holds its frames); takes effect at the "
                                "next start.")
        self.workers.setValue(int(ctx.settings.value("batch_workers", default_workers())))
        self.workers.valueChanged.connect(lambda v: ctx.settings.setValue("batch_workers", v))
        for w in (self.track_btn, self.workers, self.with_review, self.cancel_btn):
            bottom.addWidget(w)
        bottom.addStretch(1)
        row2.addWidget(self.project_btn)          # acts on the selected video
        bottom.addWidget(self.open_btn)
        lay.addLayout(bottom)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.msg = ElidedLabel("Add videos to start.", dim=True)
        lay.addWidget(self.msg)
        ctx.project_changed.connect(self._project_changed)

    # -- batch ---------------------------------------------------------------------------------
    @property
    def items(self) -> list[BatchItem]:
        return self.batch.items if self.batch else []

    def _project_changed(self):
        if self.project is not self._owner and self.task is not None:
            self.task.cancel()
            self.task.wait(10000)

    def on_enter(self):
        p = self.project
        if self._owner is not p:
            self._owner, self.batch, self.frames = p, None, {}
            found = list_batches(p)
            if found:
                self._load(found[-1])
        if self.batch is None:
            self.batch = Batch("", p.point_names)
        two = len(p.camera_ids) == 2
        for c, b in zip((1, 2), self.add_btns):
            b.setText(f"Add Camera {c} videos…" if two else "Add videos…")
            b.setVisible(c in p.camera_ids)
        self.pair_note.setText("Videos pair by name" if two else "")
        self.pair_note.setToolTip("Camera 1 and 2 videos added separately pair by file name (camera tags like cam1/cam2 "
                                  "or L/R left out), else in sorted order. A trial folder pairs its own two videos."
                                  if two else "")
        self.pair_label.setVisible(two)
        self.pair_box.setVisible(two)
        self.table.setHorizontalHeaderLabels(["Video" + ("s (Camera 1 · Camera 2)" if two else ""), "Status", "Quality",
                                              "Layout NCC", "Details"])
        self.cam_box.blockSignals(True)
        self.cam_box.clear()
        for c in p.camera_ids:
            self.cam_box.addItem(f"Camera {c}", c)
        self.cam_box.setVisible(two)
        self.cam_box.blockSignals(False)
        self.pt_box.clear()
        self.pt_box.addItems(p.point_names)
        if self.task is None:
            n = self.batch.sync_points(p.point_names)
            if n:
                self._save()
                self.msg.setText(f"The project's points changed: {n} videos will be searched again.")
            self.find()
        probs = self._problems()
        self.problems.setText("<br>".join(probs))
        self.problems.setVisible(bool(probs))
        self._fill_batches()
        self._show_range()
        self._refresh()
        self.show_selected()

    def _show_range(self):
        for w, v in ((self.start_box, self.batch.start), (self.end_box, self.batch.end or 0)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    def _set_range(self, it, start, end):
        n = self.batch.set_range(it, start, end)
        if n:
            self.msg.setText(f"The start frame changed: {n} videos will be searched again.")
        if self.batch.folder and self._save():
            self.find()
        self._refresh()
        self.show_selected()

    def _batch_range(self, _=None):
        self._set_range(None, self.start_box.value(), self.end_box.value() or None)

    def _own_range(self, _=None):
        r = self._selected()
        if r is None:
            return
        s0 = self.own_start.value()
        self._set_range(self.items[r], None if s0 < 0 else s0, self.own_end.value() or None)

    def _problems(self) -> list[str]:
        p = self.project
        out = [] if p.points_complete() else ["Place every point in every camera (step 3): they are the batch template."]
        out += [f"Camera {c.camera}: the template video is missing (step 1)." for c in p.active_cameras
                if not c.video or not os.path.isfile(c.video)]
        return out + p.border_problems()

    def _load(self, folder):
        try:
            self.batch = Batch.load(folder)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not open the batch", e)
            return
        self.frames = {}
        self.with_review.blockSignals(True)
        self.with_review.setChecked(self.batch.track_review)
        self.with_review.blockSignals(False)

    def _fill_batches(self):
        self.batch_box.blockSignals(True)
        self.batch_box.clear()
        for f in list_batches(self.project)[::-1]:
            self.batch_box.addItem(os.path.basename(f), f)
        if self.batch is not None and not self.batch.folder:
            self.batch_box.insertItem(0, "New batch (saved when videos are added)", "")
        cur = self.batch.folder if self.batch else ""
        self.batch_box.setCurrentIndex(max(0, self.batch_box.findData(cur)))
        self.batch_box.blockSignals(False)

    def _pick_batch(self, i):
        f = self.batch_box.itemData(i)
        if f and (self.batch is None or os.path.normcase(f) != os.path.normcase(self.batch.folder)):
            self._load(f)
            self.on_enter()

    def new_batch(self):
        self.batch = Batch("", self.project.point_names)
        self.frames = {}
        self.msg.setText("Add videos to start.")
        self._fill_batches()
        self._show_range()
        self._refresh()
        self.show_selected()

    def _save(self) -> bool:
        """Save the batch; its folder is made on the first save (the project must be saved)."""
        b = self.batch
        first = not b.folder
        if first:
            p = self.project
            if not p.path and not self.ctx.save_project_as():
                return False
            b.folder = batch_dir(p)
        try:
            b.save()
        except OSError as e:
            self.ctx.error("Could not save the batch", e)
            return False
        if first:
            self._fill_batches()
        return True

    # -- list ----------------------------------------------------------------------------------
    def add_videos(self, cam):
        from stereotrack.core.video import VIDEO_FILTER
        files, _ = QFileDialog.getOpenFileNames(self, f"Camera {cam} videos", self.project.folder, VIDEO_FILTER)
        if not files:
            return
        cams = self.project.camera_ids
        add_videos(self.batch, cams.index(cam), files, len(cams))
        if self._save():
            self.find()
        self._refresh()

    def pick_folders(self):
        d = QFileDialog.getExistingDirectory(self, "Trial folder, or the folder holding them", self.project.folder)
        if d:
            self.add_folders([d])

    def add_folders(self, folders):
        n = len(self.batch.items)
        skipped = add_folders(self.batch, folders, len(self.project.camera_ids))
        added = len(self.batch.items) - n
        self.msg.setText(f"Added {added} trial{'s' * (added != 1)}."
                         + (f" Skipped {len(skipped)}: " + "; ".join(skipped) if skipped else ""))
        self.msg.setToolTip("\n".join(skipped))
        if added and self._save():
            self.find()
        self._refresh()

    def dragEnterEvent(self, e):
        if self.folders_btn.isEnabled() and e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        dirs = [u.toLocalFile() for u in e.mimeData().urls() if os.path.isdir(u.toLocalFile())]
        if dirs:
            self.add_folders(dirs)
        else:
            self.msg.setText("Drop trial folders here (videos: use the Add buttons).")

    def remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        busy = [r for r in rows if self.items[r].status == "tracking"]
        for r in rows:
            if r not in busy:
                del self.batch.items[r]
        if busy:
            self.msg.setText("A video being tracked cannot be removed: press Stop first.")
        self._save()
        self._refresh()
        self.show_selected()

    def _refresh(self):
        sel = self._selected()
        items = self.items
        self.table.setRowCount(len(items))
        for r, it in enumerate(items):
            names = (f"{it.name}: " if it.name else "") + " · ".join(os.path.basename(v) if v else "(missing)"
                                                                   for v in it.videos)
            text, color = STATUS.get(it.status, (it.status, theme.FG))
            if it.status == "tracked" and np.isfinite(it.tracked_pct):
                text += f" ({it.tracked_pct:.0f} %)"
            ncc = " · ".join(f"{f.layout_ncc:.2f}" for f in it.found.values()) if it.found else ""
            q, qcolor = QUALITY.get(it.quality, ("", theme.FG))
            for c, v in enumerate((names, text, q, ncc, it.message)):
                cell = QTableWidgetItem(v)
                cell.setToolTip((it.quality_note or "No problems found") if c == 2 and q else v)
                if c in (1, 2):
                    cell.setForeground(QColor(color if c == 1 else qcolor))
                self.table.setItem(r, c, cell)
        busy = self.task is not None
        ok = not self._problems()
        ready = ok and any(all(it.videos) for it in items)
        self.track_btn.setEnabled(ready and not (busy and self.batch.tracking))
        self.cancel_btn.setEnabled(busy)
        self.batch_box.setEnabled(not busy)
        self.new_btn.setEnabled(not busy)
        for b in self.add_btns + [self.folders_btn]:
            b.setEnabled(ok)
        self.open_btn.setEnabled(bool(self.batch and self.batch.folder and os.path.isdir(self.batch.folder)))
        it = self.items[sel] if sel is not None and sel < len(items) else None
        self.project_btn.setEnabled(not busy and it is not None and len(it.found) == len(self.project.camera_ids))
        if sel is not None and sel < len(items):
            self.table.selectRow(sel)
        if not busy and items:
            n = self.batch.counts()
            poor = sum(it.quality in ("warning", "problem") for it in items)
            self.msg.setText(f"{len(items)} videos: {n['tracked']} tracked" + (f" ({poor} to check)" if poor else "")
                             + f", {n['found']} ready, {n['review']} need review, {n['failed']} failed, "
                             f"{n['pending']} not searched yet.")

    def _selected(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        return min(rows) if rows else None

    # -- review ----------------------------------------------------------------------------------
    def _frame(self, it, path):
        """The frame the item's points are on (searched on, before they are found)."""
        k = it.frame if it.found else self.batch.range_of(it)[0]
        if (path, k) not in self.frames:
            self.frames[(path, k)] = first_frame(path, k)
        return self.frames[(path, k)]

    def show_selected(self):
        r = self._selected()
        self.view.clear_overlay()
        own = r is not None and r < len(self.items) and self.items[r].status not in ("tracking", "tracked")
        for w, v in ((self.own_start, -1 if not own or self.items[r].start is None else self.items[r].start),
                     (self.own_end, (self.items[r].end or 0) if own else 0)):
            w.blockSignals(True)
            w.setValue(v)
            w.setEnabled(own)
            w.blockSignals(False)
        if r is None or r >= len(self.items):
            self.view.set_frame(None)
            self.sel_info.setText("")
            self.accept_btn.setEnabled(False)
            return
        it = self.items[r]
        cam = self.cam_box.currentData()
        cams = self.project.camera_ids
        if cam not in cams:
            return
        self._fill_pairs(it)
        path = it.videos[cams.index(cam)]
        if not path:
            return
        try:
            self.view.set_frame(self._frame(it, path), fit=True)
        except Exception as e:  # noqa: BLE001
            self.sel_info.setText(f"Cannot read the video: {e}")
            return
        f = it.found.get(cam)
        if f is not None:
            cur = self.pt_box.currentIndex()
            for i, (name, pt) in enumerate(zip(self.project.point_names, self.project.points)):
                if i < len(f.xy) and np.all(np.isfinite(f.xy[i])):
                    self.view.add_circle(f.xy[i, 0], f.xy[i, 1], f.size_px[i] / 2, pt.color, 3.5 if i == cur else 1.5)
                    self.view.add_cross(f.xy[i, 0], f.xy[i, 1], pt.color, 10)
                    self.view.add_text(f.xy[i, 0] + f.size_px[i] / 2 + 3, f.xy[i, 1], f"{name} {f.point_ncc[i]:.2f}", pt.color)
        self.sel_info.setText(it.message if it.found else "Points not searched yet: press Find points.")
        self.accept_btn.setEnabled(bool(it.found) and it.status == "review")

    def click(self, x, y):
        r = self._selected()
        if r is None:
            return
        it = self.items[r]
        cam = self.cam_box.currentData()
        f = it.found.get(cam)
        if f is None or it.status not in ("found", "review"):
            return
        i = self.pt_box.currentIndex()
        xy = np.array([x, y])
        d = np.hypot(*(f.xy - xy).T)
        d[~np.isfinite(d)] = np.inf
        k = int(np.argmin(d))
        if k != i and d[k] <= max(f.size_px[k] / 2, 6.0):   # on another point: pick it
            self.pt_box.setCurrentIndex(k)
            return
        pc = self.project.points[i].cam(cam)
        if pc.type == "marker":
            dxy, d, score = fit_disc(self._frame(it, it.videos[self.project.camera_ids.index(cam)]), xy, f.size_px[i])
            if score >= DISC_MIN_NCC:
                xy, f.size_px[i] = dxy, d
        f.xy[i] = xy
        it.status, it.message = "review", "corrected by hand: press Accept these points"
        if i + 1 < self.pt_box.count() and not np.all(np.isfinite(f.xy[i + 1])):
            self.pt_box.setCurrentIndex(i + 1)        # placing points from scratch: on to the next one
        self._save()
        self._refresh()
        self.show_selected()

    def _fill_pairs(self, it):
        self.pair_box.clear()
        if len(self.project.camera_ids) != 2:
            return
        for x in self.items:
            if x.videos[1]:
                self.pair_box.addItem(os.path.basename(x.videos[1]), x.videos[1])
        self.pair_box.setCurrentIndex(self.pair_box.findData(it.videos[1]))
        self.pair_box.setEnabled(self.task is None and it.status not in ("tracking", "tracked"))

    def pair_again(self, i):
        r = self._selected()
        v = self.pair_box.itemData(i)
        if r is None or not v or v == self.items[r].videos[1]:
            return
        try:
            repair(self.batch, self.items[r], 1, v)
        except ValueError as e:
            self.msg.setText(str(e))
            self.show_selected()
            return
        if self._save():
            self.find()
        self._refresh()
        self.show_selected()

    def open_result(self, r, _c=0):
        it = self.items[r] if r < len(self.items) else None
        if it is None or it.status != "tracked":
            return
        from stereotrack.core.results import RunResults
        try:
            self.ctx.results = RunResults.load(it.run_dir)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not open the run", e)
            return
        self._collect_runs()
        self.ctx.results_changed.emit()
        self.ctx.show_page("results")

    def open_as_project(self):
        from stereotrack.core.project import PROJECT_EXT, Project
        r = self._selected()
        if r is None or self.task is not None:
            return
        it = self.items[r]
        path = os.path.join(self.batch.folder, it.label + PROJECT_EXT)
        if not self.ctx.maybe_save():
            return
        try:
            if os.path.isfile(path):                  # opened before: keep what was done there
                p = Project.load(path)
            else:
                p = item_project(self.project, it, self.batch.range_of(it)[1])
                p.name = it.label
                p.runs = [it.run_dir] if it.status == "tracked" else []
                p.save(path)
        except Exception as e:  # noqa: BLE001
            self.ctx.error("Could not open the video as a project", e)
            return
        self.ctx.set_project(p, "results" if p.runs else "points")

    def accept_points(self):
        r = self._selected()
        if r is None:
            return
        it = self.items[r]
        it.status, it.message = "found", "checked by hand"
        self._save()
        self._refresh()
        self.show_selected()

    def _review_toggled(self, on):
        if self.batch is not None:
            self.batch.track_review = on            # read by the running batch too
            if self.batch.folder:
                self._save()

    # -- work ----------------------------------------------------------------------------------
    def find(self):
        """Search the videos not searched yet, in the background (no tracking)."""
        b = self.batch
        if self.task is None and b is not None and b.folder and b.next_item() is not None and not self._problems():
            self._start(track=False)

    def track(self):
        if self.task is not None:                    # searching now: track as well, in the same run
            self.batch.tracking = True
            self._refresh()
            return
        self._start(track=True)

    def _start(self, track: bool):
        p = self.project
        if not p.path and not self.ctx.save_project_as():
            return
        if track:
            self.ctx.save_project()
        if not self._save():
            return
        b = self.batch
        b.tracking = track
        b.track_review = self.with_review.isChecked()
        template = copy.deepcopy(p)                  # editing the project from here on does not change this batch
        n = self.workers.value()
        self.task = Task(lambda prog, cancel: work(template, b, prog, cancel, n), name="batch tracking")
        self.task.progressed.connect(self._progress)
        self.task.succeeded.connect(self._done)
        self.task.failed.connect(self._failed)
        self.task.start()
        self._refresh()
        self.ctx.refresh_steps()

    def _progress(self, f, m):
        self.bar.setValue(int(1000 * f))
        self.msg.setText(m)
        if time.monotonic() - self._last > 0.5:        # the table and the step rail, not on every frame
            self._last = time.monotonic()
            self._collect_runs()
            self._refresh()
            self.ctx.refresh_steps()

    def _collect_runs(self):
        """Tracked videos go into the project's runs as they finish (seen in Results)."""
        p = self._owner
        if p is None or p is not self.project:
            return
        known = {os.path.normcase(r) for r in p.runs}
        for it in self.items:
            if it.status == "tracked" and it.run_dir and os.path.normcase(it.run_dir) not in known:
                p.runs.append(it.run_dir)
                p.dirty = True

    def _finish(self):
        self.task = None
        if self.batch is not None:
            self.batch.tracking = False
        self._collect_runs()
        if self.project is not None and self.project is self._owner and self.project.dirty and self.project.path:
            self.ctx.save_project()
        self._refresh()
        self.show_selected()
        self.ctx.refresh_steps()

    def _done(self, _):
        self._finish()
        self.bar.setValue(1000)
        self.find()                                  # videos added just as the worker finished
        if self.isVisible():
            return
        n = self.batch.counts() if self.batch else {}
        self.ctx.statusBar().showMessage(f"Batch done: {n.get('tracked', 0)} tracked, {n.get('review', 0)} need review, "
                                         f"{n.get('failed', 0)} failed.", 15000)

    def _failed(self, msg, tb):
        self._finish()
        if msg != "Cancelled.":
            self.ctx.error("Batch stopped", msg, tb)
        else:
            self.msg.setText("Stopped. Videos already tracked are kept; Start tracking continues with the rest.")

    def cancel(self):
        if self.task is not None:
            self.task.cancel()
            self.msg.setText("Stopping…")

    def open_folder(self):
        if self.batch and self.batch.folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.batch.folder))

    def status(self):
        p = self.project
        if not p.points_complete():
            return "locked", "Place the points first"
        b = self.batch if self._owner is p else None
        if b is None or not b.items:
            return "todo", "Many videos with these points"
        n = b.counts()
        if self.task is not None:
            return "todo", f"Running: {n['tracked']} of {len(b.items)} tracked"
        if n["review"]:
            return "warn", f"{n['review']} of {len(b.items)} need review"
        poor = sum(it.quality == "problem" for it in b.items)
        if poor:
            return "warn", f"{poor} of {len(b.items)} tracked poorly"
        if n["tracked"] == len(b.items):
            return "done", f"{n['tracked']} videos tracked"
        return "todo", f"{n['tracked']} of {len(b.items)} tracked"

    def shutdown(self):
        if self.task is not None:
            self.task.cancel()
            self.task.wait(10000)
