"""Batch tracking: one set of points (the project's) tracked through many
videos (or synchronized video pairs) with no clicking.

The project's points, placed once on its own video, are the batch template.
In each new video the points are found automatically on the first frame:

1. Pattern search. Each point's template (cut from the project's video, as
   for tracking) is correlated over the whole frame. Since all markers look
   alike, a single marker would match every marker; instead the points are
   found together as their layout: the shift of the whole layout that makes
   all templates match best on average. A small tolerance (a quarter of a
   diameter, at least 2 px) lets each point sit slightly off the reference
   layout, so a specimen mounted a little differently is still found.
2. Each point is then refined alone near its place in the shifted layout, and
   markers are snapped to their centre with the disc fit (as a click is).
3. The video is accepted only when the layout match is confident (mean NCC
   and margin over the next-best shift, as the tracker's nccMin and
   marginMin), every point matches confidently, no two points coincide and,
   with a stereo calibration, both cameras agree (epipolar distance).
   Videos that fail are marked for review and not tracked.

Each accepted video is tracked with the project's settings into its own
run folder. A batch lives in runs/Batch_<date>/: batch.json (the videos, what
was found, corrections and status, saved after every change, so a batch can
be closed and continued), batch_summary.csv and one run folder per video.
The work is a queue (work()): videos still to search are searched first,
then, while batch.tracking is on, found videos are tracked one by one; a
video accepted after review simply joins the queue. A tracked video gets a
quality grade from the run's diagnosis (summary.diagnose).
Stereo videos are paired by file name with the camera tag left out
(trial01_cam1 with trial01_cam2, left/right, L/R, or the same name in two
folders), else in sorted order; pairs whose lengths differ go to review.
Frames: a batch has a frame range (start, end), which a video can override.
The points are searched on the start frame; when they are not found there
confidently (markers still hidden, a hand in the way) a few later frames are
tried (LATER), and tracking starts on the first frame where they are found.
Videos are tracked one at a time in a worker thread, or several at once in
worker processes (work(..., workers=n)); the search stays in the calling
thread, so new videos are searched while others are tracked.
Limits: the layout may move anywhere in the image but is not searched over
rotation or zoom; a layout turned more than about a quarter diameter at its
outer points, or zoomed, is marked for review.
"""
from __future__ import annotations

import copy
import csv
import datetime as _dt
import json
import multiprocessing
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait

import cv2
import numpy as np
from scipy import ndimage

from .discfit import DISC_MIN_NCC, fit_disc
from .ncc import match_template
from .tracker import make_templates
from .video import VIDEO_EXTENSIONS, count_frames, iter_frames

LAYOUT_TOL = 0.25        # tolerance on each point's place in the layout, fraction of its diameter
BATCH_FILE = "batch.json"
BATCH_VERSION = 1
QUALITY = ("ok", "info", "warning", "problem")
LATER = (0.05, 0.1, 0.2, 0.4)   # later frames searched, as fractions of the frame range, when the start frame fails


@dataclass
class Reference:
    """One camera's batch template: templates cut on the project's start frame."""
    camera: int
    names: list[str]
    xy: np.ndarray                    # (M, 2) reference positions (MATLAB pixels)
    size_px: np.ndarray               # (M,)
    point_type: list[str]
    templates: list[np.ndarray]
    anchors: np.ndarray               # (M, 2)
    nccMin: float
    marginMin: float
    subpixel: str


@dataclass
class Found:
    xy: np.ndarray                    # (M, 2), NaN where not found
    size_px: np.ndarray               # (M,)
    point_ncc: np.ndarray             # (M,) NCC of each point's own template at its found place
    layout_ncc: float = float("nan")  # mean NCC of the whole layout at the best shift
    margin: float = float("nan")      # layout NCC minus the best other shift's
    shift: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict:
        return {"xy": self.xy.tolist(), "size_px": self.size_px.tolist(), "point_ncc": self.point_ncc.tolist(),
                "layout_ncc": self.layout_ncc, "margin": self.margin, "shift": self.shift.tolist(),
                "problems": list(self.problems)}

    @classmethod
    def from_dict(cls, d) -> "Found":
        return cls(np.asarray(d["xy"], float).reshape(-1, 2), np.asarray(d["size_px"], float),
                   np.asarray(d["point_ncc"], float), float(d["layout_ncc"]), float(d["margin"]),
                   np.asarray(d["shift"], float), list(d.get("problems", [])))


@dataclass
class BatchItem:
    videos: list[str]                                 # one per camera of the project
    status: str = "pending"                           # pending | found | review | tracking | tracked | failed
    message: str = ""
    found: dict[int, Found] = field(default_factory=dict)
    run_dir: str = ""
    tracked_pct: float = float("nan")
    quality: str = ""                                 # once tracked: ok | info | warning | problem (worst advice)
    quality_note: str = ""                            # the advice titles, "; "-joined
    start: int | None = None                          # own frame range (end None = to the end); start None = the batch's
    end: int | None = None
    frame: int = 0                                    # the frame the points were found on: tracking starts there
    name: str = ""                                    # its folder's name when added as a folder, else the video's

    @property
    def label(self) -> str:
        return self.name or os.path.splitext(os.path.basename(next((v for v in self.videos if v), "video")))[0]

    def to_dict(self, folder: str) -> dict:
        return {"videos": list(self.videos), "status": self.status, "message": self.message,
                "found": {str(c): f.to_dict() for c, f in self.found.items()},
                "run_dir": os.path.relpath(self.run_dir, folder) if self.run_dir else "", "tracked_pct": self.tracked_pct,
                "quality": self.quality, "quality_note": self.quality_note, "start": self.start, "end": self.end,
                "frame": self.frame, "name": self.name}

    @classmethod
    def from_dict(cls, d, folder: str) -> "BatchItem":
        it = cls(list(d["videos"]), d.get("status", "pending"), d.get("message", ""),
                 {int(c): Found.from_dict(f) for c, f in (d.get("found") or {}).items()},
                 os.path.normpath(os.path.join(folder, d["run_dir"])) if d.get("run_dir") else "",
                 float(d.get("tracked_pct", float("nan"))), d.get("quality", ""), d.get("quality_note", ""),
                 d.get("start"), d.get("end"), int(d.get("frame", 0)), d.get("name", ""))
        if it.status == "tracking":                   # interrupted (closed or crashed): track it again
            it.status, it.message = "found", "tracking was interrupted: will be tracked again"
        return it


class Batch:
    """A saved batch: its folder, its videos and their state. The GUI and the
    worker thread share the items; save() may be called from either."""

    def __init__(self, folder: str, point_names: list[str], items: list[BatchItem] | None = None,
                 track_review: bool = False):
        self.folder = folder
        self.point_names = list(point_names)
        self.items: list[BatchItem] = items or []
        self.track_review = track_review
        self.start, self.end = 0, None                # frame range of every video without its own
        self.tracking = False                         # not saved: the worker tracks found videos while on
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return os.path.basename(self.folder)

    @property
    def summary_path(self) -> str:
        return os.path.join(self.folder, "batch_summary.csv")

    def save(self):
        # ponytail: one lock for the whole file; an item edited during the dump is caught by the next save
        with self._lock:
            os.makedirs(self.folder, exist_ok=True)
            d = {"format": "StereoTrack batch", "version": BATCH_VERSION, "point_names": self.point_names,
                 "track_review": self.track_review, "start": self.start, "end": self.end, "items": [it.to_dict(self.folder) for it in list(self.items)]}
            path = os.path.join(self.folder, BATCH_FILE)
            with open(path + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(d, fh, indent=1)
            os.replace(path + ".tmp", path)

    @classmethod
    def load(cls, folder: str) -> "Batch":
        with open(os.path.join(folder, BATCH_FILE), encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("format") != "StereoTrack batch":
            raise ValueError(f"{folder} does not hold a StereoTrack batch.")
        if int(d.get("version", 1)) > BATCH_VERSION:
            raise ValueError("This batch was saved by a newer StereoTrack.")
        b = cls(folder, d.get("point_names", []), [BatchItem.from_dict(x, folder) for x in d.get("items", [])],
                bool(d.get("track_review", False)))
        b.start, b.end = int(d.get("start", 0) or 0), d.get("end")
        return b

    def range_of(self, it: BatchItem) -> tuple[int, int | None]:
        """The video's frame range: its own when it.start is set (end None = to its end), else the batch's."""
        return (self.start, self.end) if it.start is None else (it.start, it.end)

    def set_range(self, it: BatchItem | None, start: int | None, end: int | None) -> int:
        """Set the batch's frame range (it None) or one video's (None = the
        batch's). Videos whose start frame changes are searched again (not
        those tracked already). Returns how many."""
        before = [self.range_of(x)[0] for x in self.items]
        if it is None:
            self.start, self.end = int(start or 0), end
        else:
            it.start, it.end = start, end
        n = 0
        for x, s0 in zip(self.items, before):
            if self.range_of(x)[0] != s0 and x.status in ("found", "review"):
                x.status, x.message, x.found = "pending", "the start frame changed: will be searched again", {}
                n += 1
        return n

    def sync_points(self, names: list[str]) -> int:
        """The project's points changed since the points were found: search
        again in the videos not tracked yet. Returns how many were reset."""
        if list(names) == self.point_names:
            return 0
        n = 0
        for it in self.items:
            if it.status in ("found", "review"):
                it.status, it.message, it.found = "pending", "the project's points changed: will be searched again", {}
                n += 1
        self.point_names = list(names)
        return n

    def next_item(self) -> BatchItem | None:
        """The next job: a video to search, else (while tracking) one to track."""
        for it in list(self.items):
            if it.status == "pending" and all(it.videos):
                return it
        if self.tracking:
            for it in list(self.items):
                if all(it.videos) and (it.status == "found" or (it.status == "review" and self.track_review)):
                    return it
        return None

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in ("pending", "found", "review", "tracking", "tracked", "failed")}
        for it in self.items:
            out[it.status] = out.get(it.status, 0) + 1
        return out


def list_batches(project) -> list[str]:
    """The project's saved batch folders, oldest first."""
    d = project.runs_dir
    if not project.path or not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, n) for n in os.listdir(d) if os.path.isfile(os.path.join(d, n, BATCH_FILE)))


_CAM_TAG = re.compile(r"(?<![a-z0-9])(cam(?:era)?[ _-]?\d+|c\d|left|right|l|r)(?![a-z0-9])")


def pair_key(path: str) -> str:
    """The file name without its camera tag: trial01_cam2.mp4 -> trial01."""
    s = _CAM_TAG.sub("", os.path.splitext(os.path.basename(path))[0].lower())
    return re.sub(r"[ _.\-]+", "_", s).strip("_")


def add_videos(batch: "Batch", slot: int, files: list[str], n_cams: int) -> None:
    """Add one camera's videos (slot = its index in the project's cameras).
    With two cameras each is paired by pair_key with an item missing that
    camera; when no name matches at all (names say nothing about the
    pairing), they fill those items in sorted order."""
    files = sorted(files)
    if n_cams == 1:
        batch.items += [BatchItem([f]) for f in files]
        return
    open_ = [it for it in batch.items if not it.videos[slot]]
    by_key: dict[str, BatchItem] = {}
    for it in open_:
        by_key.setdefault(pair_key(next(v for v in it.videos if v)), it)
    left = []
    for f in files:
        it = by_key.pop(pair_key(f), None)
        if it is None:
            left.append(f)
        else:
            it.videos[slot] = f
            open_.remove(it)
    if len(left) < len(files):
        open_ = []                                    # some names matched: the rest have no partner yet
    for f in left:
        if open_:
            open_.pop(0).videos[slot] = f
        else:
            v = [""] * n_cams
            v[slot] = f
            batch.items.append(BatchItem(v))


def _videos_in(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(VIDEO_EXTENSIONS) and os.path.isfile(os.path.join(folder, f)))


def add_folders(batch: "Batch", folders: list[str], n_cams: int) -> list[str]:
    """Add one item per folder holding one trial's videos (Camera 1's first
    in sorted order: cam1/cam2, L/R, left/right), named after the folder. A
    folder without videos adds each of its subfolders instead, so the parent
    of the trial folders can be picked. Returns why folders were skipped."""
    have = {v for it in batch.items for v in it.videos}
    skipped = []
    for d in sorted(folders):
        vids = _videos_in(d)
        if not vids:
            subs = sorted(os.path.join(d, f) for f in os.listdir(d) if os.path.isdir(os.path.join(d, f)))
            subs = [s for s in subs if _videos_in(s)]
            if subs:
                skipped += add_folders(batch, subs, n_cams)
            else:
                skipped.append(f"{os.path.basename(d)}: no videos")
            continue
        name = os.path.basename(os.path.normpath(d))
        if have.intersection(vids):
            skipped.append(f"{name}: already in the batch")
        elif n_cams == 1:
            batch.items += [BatchItem([v], name=name if len(vids) == 1 else "") for v in vids]
        elif len(vids) != n_cams:
            skipped.append(f"{name}: {len(vids)} videos, not {n_cams}")
        else:
            batch.items.append(BatchItem(vids, name=name))
    return skipped


def repair(batch: "Batch", item: BatchItem, slot: int, video: str) -> None:
    """Pair item with another video of camera slot: swapped with the item
    that holds it, and both are searched again."""
    other = next((x for x in batch.items if x is not item and x.videos[slot] == video), None)
    for x in (item, other):
        if x is not None and x.status in ("tracking", "tracked"):
            raise ValueError(f"{x.label} is already tracked: remove it first to pair it again.")
    if other is not None:
        other.videos[slot] = item.videos[slot]
    item.videos[slot] = video
    for x in (item, other):
        if x is not None:
            x.status, x.message, x.found = "pending", "paired again: will be searched again", {}


def first_frame(path: str, k: int = 0) -> np.ndarray:
    for _, fr in iter_frames(path, k, k + 1):
        return fr
    raise ValueError(f"{os.path.basename(path)} has no frame {k}.")


def references(project) -> list[Reference]:
    """The batch template of every camera, from the project's start frame."""
    out = []
    for c in project.active_cameras:
        cfg = project.camera_config(c.camera)
        if not make_templates(cfg, first_frame(c.video, project.start_frame)):
            raise ValueError(f"Camera {c.camera}: a point's template leaves the frame or has no contrast.")
        P = cfg.params
        out.append(Reference(c.camera, list(cfg.point_names), np.asarray(cfg.initial_xy, float), np.asarray(cfg.size_px, float),
                             list(cfg.point_type), cfg.templates, np.asarray(cfg.anchors, float), P.nccMin, P.marginMin,
                             P.subpixel))
    return out


def find_points(frame: np.ndarray, ref: Reference) -> Found:
    """Find the reference layout in frame (see the module notes)."""
    M = len(ref.names)
    H, W = frame.shape[:2]
    big = float(H + W)
    maps, q = [], []
    for i in range(M):
        m = match_template(frame, ref.templates[i], ref.anchors[i], ref.xy[i], big, None, 0, ref.subpixel, with_margin=False)
        if m.V is None:
            return Found(np.full((M, 2), np.nan), ref.size_px.copy(), np.full(M, np.nan),
                         problems=["the template is larger than the frame"])
        tol = max(2, int(round(LAYOUT_TOL * ref.size_px[i])))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        maps.append(cv2.dilate(m.V.astype(np.float32), k))
        # V[r, c] is the point at p0 + [c r]; p0 - xy is an integer offset (the template is cut on whole pixels)
        q.append(np.rint(m.p0 - ref.xy[i]).astype(int))
    # shift s puts point i at xy_i + s, i.e. at V_i[s - q_i]: valid while inside every map
    lo = np.max([qi for qi in q], axis=0)
    hi = np.min([qi + np.array(V.shape[::-1]) - 1 for qi, V in zip(q, maps)], axis=0)
    if np.any(hi < lo):
        return Found(np.full((M, 2), np.nan), ref.size_px.copy(), np.full(M, np.nan),
                     problems=["the layout does not fit in the frame"])
    acc = np.zeros((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1), np.float32)
    for qi, V in zip(q, maps):
        acc += V[lo[1] - qi[1]:hi[1] - qi[1] + 1, lo[0] - qi[0]:hi[0] - qi[0] + 1]
    acc /= M
    peak = float(acc.max())
    # The tolerance makes the best shift a small plateau: take its centre, and do not count it as a rival.
    lab, _ = ndimage.label(acc >= peak - 1e-6)
    top = lab == lab.flat[int(np.argmax(acc))]
    r, c = (int(round(v)) for v in ndimage.center_of_mass(top))
    # margin: best other local maximum at least half a diameter away (a layout shifted by one marker spacing)
    r0 = 0.5 * float(np.min(ref.size_px))
    ys, xs = np.ogrid[:acc.shape[0], :acc.shape[1]]
    others = (acc == ndimage.maximum_filter(acc, size=3)) & ~top & ((xs - c) ** 2 + (ys - r) ** 2 >= r0 * r0)
    margin = peak - (max(float(acc[others].max()), 0.0) if others.any() else 0.0)
    shift = np.array([c + lo[0], r + lo[1]], float)
    f = Found(np.full((M, 2), np.nan), ref.size_px.copy(), np.full(M, np.nan), peak, margin, shift)
    if peak < ref.nccMin:
        f.problems.append(f"layout match NCC {peak:.2f} is below {ref.nccMin:.2f}")
    if margin < ref.marginMin:
        f.problems.append(f"layout match is ambiguous (margin {margin:.2f} below {ref.marginMin:.2f})")
    # each point alone, near its place in the shifted layout; then markers snap to their centre
    for i in range(M):
        pred = ref.xy[i] + shift
        tol = max(2.0, LAYOUT_TOL * ref.size_px[i]) + 1
        placed = f.xy[np.all(np.isfinite(f.xy), axis=1)]
        m = match_template(frame, ref.templates[i], ref.anchors[i], pred, tol, placed if len(placed) else None,
                           0.5 * ref.size_px[i], ref.subpixel, with_margin=False)
        if not np.isfinite(m.peak):
            f.problems.append(f"{ref.names[i]} not found")
            continue
        xy, f.point_ncc[i] = m.xy, m.peak
        if ref.point_type[i] == "marker":
            dxy, d, score = fit_disc(frame, xy, ref.size_px[i])
            if score >= DISC_MIN_NCC and np.hypot(*(dxy - xy)) <= LAYOUT_TOL * ref.size_px[i]:
                xy, f.size_px[i] = dxy, d
        f.xy[i] = xy
        if m.peak < ref.nccMin:
            f.problems.append(f"{ref.names[i]} matches with NCC {m.peak:.2f} only")
    for a in range(M):
        for b in range(a + 1, M):
            if np.hypot(*(f.xy[a] - f.xy[b])) < 0.5 * min(f.size_px[a], f.size_px[b]):
                f.problems.append(f"{ref.names[a]} and {ref.names[b]} landed on the same spot")
    return f


def stereo_problems(found: dict[int, Found], names, cal, threshold_px: float) -> list[str]:
    """Points whose two cameras do not see the same physical point."""
    if cal is None or len(found) != 2:
        return []
    f1, f2 = found[1], found[2]
    ok = np.all(np.isfinite(np.hstack([f1.xy, f2.xy])), axis=1)
    d = np.full(len(names), np.nan)
    if ok.any():
        d[ok] = cal.epipolar_distance(f1.xy[ok], f2.xy[ok])
    return [f"{n}: the cameras disagree (epipolar distance {v:.1f} px)" for n, v in zip(names, d) if v > threshold_px]


def _search(project, item: BatchItem, refs: list[Reference], k: int):
    found, problems = {}, []
    for ref, video in zip(refs, item.videos):
        f = find_points(first_frame(video, k), ref)
        found[ref.camera] = f
        problems += [f"Camera {ref.camera}: {p}" for p in f.problems]
    if project.stereo:
        problems += stereo_problems(found, refs[0].names, project.calibration, project.run_settings.epiThresholdPx)
    return found, problems


def locate(project, item: BatchItem, refs: list[Reference], start: int = 0, end: int | None = None) -> BatchItem:
    """Find the points on frame start of the item's video(s), else on the
    first of a few later frames (LATER) where they are found confidently."""
    try:
        found, problems = _search(project, item, refs, start)
    except Exception as e:  # noqa: BLE001  (unreadable video, start beyond its end)
        item.status, item.message = "failed", str(e)
        return item
    k = start
    n = [count_frames(v) for v in item.videos] if problems or len(item.videos) == 2 else []
    if problems:
        last = min(n) - 1 if end is None else min(end, min(n) - 1)
        for k2 in sorted({start + int(round(f * (last - start))) for f in LATER} - {start}):
            try:
                f2, p2 = _search(project, item, refs, k2)
            except Exception:  # noqa: BLE001
                break
            if not p2:
                found, problems, k = f2, p2, k2
                break
    item.found, item.frame = found, k
    if len(n) == 2 and abs(n[0] - n[1]) > max(2, 0.01 * max(n)):
        problems.append(f"the two videos differ in length ({n[0]} and {n[1]} frames): check the pairing")
    item.status = "review" if problems else "found"
    item.message = ("; ".join(problems) if problems else
                    "all points found" if k == start else f"all points found on frame {k} (not on frame {start})")
    return item


def set_points(project, cam: int, xy) -> None:
    """Move camera cam's points to xy (a reviewed correction), keeping their sizes."""
    for p, v in zip(project.points, np.asarray(xy, float)):
        p.cam(cam).xy = [float(v[0]), float(v[1])]


def item_project(project, item: BatchItem, end: int | None = None):
    """A copy of the project for one batch video: its video(s), the found
    points, tracked from the frame they were found on to end (None = the
    end of the video), no runs of its own."""
    if end is not None and end <= item.frame:
        raise ValueError(f"the end frame {end} is not after the frame the points were found on ({item.frame})")
    p = copy.deepcopy(project)
    p.runs = []
    p.start_frame, p.end_frame = item.frame, end
    p.run_settings.frameRange = p.frame_range()       # never the template project's last range
    for ref_cam, video in zip(p.camera_ids, item.videos):
        p.set_video(ref_cam, video)
        f = item.found[ref_cam]
        for pt, xy, d in zip(p.points, f.xy, f.size_px):
            pc = pt.cam(ref_cam)
            pc.xy = [float(xy[0]), float(xy[1])]
            if pc.type == "marker":
                pc.size_px = float(d)
    return p


def write_summary(path: str, items: list[BatchItem], names: list[str]):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cams = sorted({c for it in items for c in it.found})
        head = ["video", "status", "message", "tracked_pct", "quality", "quality_note", "run_folder"]
        for c in cams:
            head += [f"cam{c}_layout_ncc", f"cam{c}_margin"] + [f"cam{c}_{n}_{a}" for n in names for a in ("x", "y", "ncc")]
        w.writerow(head)
        for it in items:
            row = [";".join(it.videos), it.status, it.message, f"{it.tracked_pct:.1f}", it.quality, it.quality_note, it.run_dir]
            for c in cams:
                f = it.found.get(c)
                if f is None:
                    row += [""] * (2 + 3 * len(names))
                    continue
                row += [f"{f.layout_ncc:.4f}", f"{f.margin:.4f}"]
                for i in range(len(names)):
                    row += [f"{f.xy[i, 0]:.3f}", f"{f.xy[i, 1]:.3f}", f"{f.point_ncc[i]:.4f}"]
            w.writerow(row)


def batch_dir(project, create: bool = True) -> str:
    base = os.path.join(project.runs_dir, "Batch_" + _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    d, k = base, 2
    while os.path.exists(d):
        d, k = f"{base}_{k}", k + 1
    if create:
        os.makedirs(d)
    return d


def _run_dir(batch: Batch, it: BatchItem) -> str:
    """The item's run folder: kept when tracked again, else a new name unique in the batch."""
    if it.run_dir:
        return it.run_dir
    taken = {os.path.normcase(x.run_dir) for x in batch.items if x.run_dir}
    d, k = os.path.join(batch.folder, it.label), 2
    while os.path.normcase(d) in taken or os.path.exists(d):
        d, k = os.path.join(batch.folder, f"{it.label}_{k}"), k + 1
    return d


_JOB_Q = _JOB_EV = None                               # a worker process's progress queue and cancel event


def _job_init(q, ev):
    global _JOB_Q, _JOB_EV
    _JOB_Q, _JOB_EV = q, ev


def _track_job(p, run_dir: str, key: int, q=None, ev=None):
    """Track one batch video (in a worker thread, or process: then q and ev
    come from _job_init). Returns (tracked %, quality, quality note)."""
    from .pipeline import run_tracking
    from .summary import diagnose
    q = _JOB_Q if q is None else q
    ev = _JOB_EV if ev is None else ev
    last = [0.0]

    def prog(f, m):
        if time.monotonic() - last[0] > 0.2:
            last[0] = time.monotonic()
            q.put((key, f, m))
    R = run_tracking(p.jobs(), copy.deepcopy(p.run_settings), run_dir, p.calibration if p.stereo else None,
                     p.output_frame, prog, ev, scale=p.scale_calibration if p.single_camera else None)
    rates = [100 * np.mean(np.isfinite(c.X[c.flag[:, 0] != 8])) for c in R.cams]
    adv = diagnose(R)
    return (float(np.min(rates)) if rates else float("nan"), max((a.level for a in adv), key=QUALITY.index),
            "; ".join(a.title for a in adv if a.level != "ok"))


def _pool(workers: int):
    if workers <= 1:
        return ThreadPoolExecutor(1), queue.Queue(), threading.Event()
    ctx = multiprocessing.get_context("spawn")
    q, ev = ctx.Queue(), ctx.Event()
    return ProcessPoolExecutor(workers, mp_context=ctx, initializer=_job_init, initargs=(q, ev)), q, ev


def default_workers() -> int:
    """Videos tracked at once by default: a quarter of the logical cores, 1 to 4."""
    return max(1, min(4, (os.cpu_count() or 4) // 4))


def work(project, batch: Batch, progress=None, cancel: threading.Event | None = None, workers: int = 1) -> Batch:
    """Run the batch's queue until nothing is left to do (see next_item),
    tracking up to `workers` videos at once (more than 1: in processes).
    project is the template, not modified; the GUI passes a copy taken when
    the batch starts, so editing the project meanwhile does not change it.
    Saves the batch and batch_summary.csv after every video."""
    from .pipeline import Cancelled
    progress = progress or (lambda f, m: None)
    cancel = cancel or threading.Event()
    refs = None
    names = project.point_names
    pool = q = ev = None
    running: dict = {}                                # future -> item
    frac: dict[int, tuple[float, str]] = {}          # id(item) -> its tracking progress

    def settled():
        return sum(x.status in ("tracked", "failed") or (x.status == "review" and not batch.track_review)
                   or (x.status == "found" and not batch.tracking) for x in batch.items)

    def collect(fu, it):
        try:
            it.tracked_pct, it.quality, it.quality_note = fu.result()
            s0 = batch.range_of(it)[0]
            it.status, it.message = "tracked", ("tracked" if it.frame == s0 else
                                                f"tracked from frame {it.frame} (points not found on frame {s0})")
        except Cancelled:
            it.status, it.message = "found", "stopped while tracking: will be tracked again"
        except Exception as e:  # noqa: BLE001  (one bad video must not stop the batch)
            it.status, it.message = "failed", f"{type(e).__name__}: {e}"
        frac.pop(id(it), None)
        batch.save()
        write_summary(batch.summary_path, batch.items, names)

    try:
        while True:
            if cancel.is_set():
                raise Cancelled()
            n = max(len(batch.items), 1)
            it = batch.next_item()
            if it is not None and it.status == "pending":
                refs = refs or references(project)
                progress(settled() / n, f"{it.label}: finding the points")
                locate(project, it, refs, *batch.range_of(it))
                batch.save()
                write_summary(batch.summary_path, batch.items, names)
                continue
            if it is not None and len(running) < workers:
                if pool is None:
                    pool, q, ev = _pool(workers)
                it.run_dir = _run_dir(batch, it)
                it.status, it.message = "tracking", "tracking…"
                batch.save()
                try:
                    p = item_project(project, it, batch.range_of(it)[1])
                    running[pool.submit(_track_job, p, it.run_dir, id(it), *((q, ev) if workers <= 1 else ()))] = it
                except Exception as e:  # noqa: BLE001
                    it.status, it.message = "failed", f"{type(e).__name__}: {e}"
                    batch.save()
                continue
            if not running:
                break
            done, _ = wait(running, timeout=0.25, return_when=FIRST_COMPLETED)
            while True:
                try:
                    key, f, m = q.get_nowait()
                except queue.Empty:
                    break
                frac[key] = (f, m)
            k = settled()
            busy = list(running.values())
            f = (k + sum(frac.get(id(x), (0.0, ""))[0] for x in busy)) / n
            if len(busy) == 1:
                progress(f, f"{busy[0].label} ({k + 1}/{n}): {frac.get(id(busy[0]), (0, 'starting…'))[1]}")
            else:
                progress(f, f"Tracking {len(busy)} videos at once: "
                         + " · ".join(f"{x.label} {100 * frac.get(id(x), (0.0, ''))[0]:.0f} %" for x in busy))
            for fu in done:
                collect(fu, running.pop(fu))
    except BaseException:
        if running:                                   # stop the others, keep what finished meanwhile
            ev.set()
            for fu, it in running.items():
                try:
                    fu.exception()
                except BaseException:  # noqa: BLE001
                    pass
                collect(fu, it)
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    progress(1.0, "Batch done")
    return batch


def run_batch(project, items: list[BatchItem], out_dir: str, progress=None, cancel: threading.Event | None = None,
              track_review: bool = False, workers: int = 1) -> list[BatchItem]:
    """Find and track every item into the batch folder out_dir (the CLI's
    batch). Items marked for review are skipped unless track_review."""
    b = Batch(out_dir, project.point_names, items, track_review)
    b.tracking = True
    work(project, b, progress, cancel, workers)
    return items
