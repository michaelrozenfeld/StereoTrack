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
run folder, Run folders and a batch_summary.csv go into runs/Batch_<date>.
Limits: the layout may move anywhere in the image but is not searched over
rotation or zoom; a layout turned more than about a quarter diameter at its
outer points, or zoomed, is marked for review.
"""
from __future__ import annotations

import copy
import csv
import datetime as _dt
import os
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage

from .discfit import DISC_MIN_NCC, fit_disc
from .ncc import match_template
from .tracker import make_templates
from .video import iter_frames

LAYOUT_TOL = 0.25        # tolerance on each point's place in the layout, fraction of its diameter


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


@dataclass
class BatchItem:
    videos: list[str]                                 # one per camera of the project
    status: str = "pending"                           # pending | found | review | tracked | failed
    message: str = ""
    found: dict[int, Found] = field(default_factory=dict)
    run_dir: str = ""
    tracked_pct: float = float("nan")

    @property
    def label(self) -> str:
        return os.path.splitext(os.path.basename(self.videos[0]))[0]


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


def locate(project, item: BatchItem, refs: list[Reference]) -> BatchItem:
    """Find the points on the first frame of the item's video(s)."""
    item.found, problems = {}, []
    for ref, video in zip(refs, item.videos):
        try:
            f = find_points(first_frame(video), ref)
        except Exception as e:  # noqa: BLE001  (unreadable video)
            item.status, item.message = "failed", f"Camera {ref.camera}: {e}"
            return item
        item.found[ref.camera] = f
        problems += [f"Camera {ref.camera}: {p}" for p in f.problems]
    if project.stereo:
        problems += stereo_problems(item.found, refs[0].names, project.calibration, project.run_settings.epiThresholdPx)
    item.status = "review" if problems else "found"
    item.message = "; ".join(problems) if problems else "all points found"
    return item


def set_points(project, cam: int, xy) -> None:
    """Move camera cam's points to xy (a reviewed correction), keeping their sizes."""
    for p, v in zip(project.points, np.asarray(xy, float)):
        p.cam(cam).xy = [float(v[0]), float(v[1])]


def item_project(project, item: BatchItem):
    """A copy of the project for one batch video: its video(s), the found
    points, the whole video, no runs of its own."""
    p = copy.deepcopy(project)
    p.runs = []
    p.start_frame, p.end_frame = 0, None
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
        head = ["video", "status", "message", "tracked_pct", "run_folder"]
        for c in cams:
            head += [f"cam{c}_layout_ncc", f"cam{c}_margin"] + [f"cam{c}_{n}_{a}" for n in names for a in ("x", "y", "ncc")]
        w.writerow(head)
        for it in items:
            row = [";".join(it.videos), it.status, it.message, f"{it.tracked_pct:.1f}", it.run_dir]
            for c in cams:
                f = it.found.get(c)
                if f is None:
                    row += [""] * (2 + 3 * len(names))
                    continue
                row += [f"{f.layout_ncc:.4f}", f"{f.margin:.4f}"]
                for i in range(len(names)):
                    row += [f"{f.xy[i, 0]:.3f}", f"{f.xy[i, 1]:.3f}", f"{f.point_ncc[i]:.4f}"]
            w.writerow(row)


def batch_dir(project) -> str:
    d = os.path.join(project.runs_dir, "Batch_" + _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(d, exist_ok=False)
    return d


def run_batch(project, items: list[BatchItem], out_dir: str, progress=None, cancel: threading.Event | None = None,
              track_review: bool = False) -> list[BatchItem]:
    """Locate (if not done) and track every item. Items marked for review are
    skipped unless track_review. Writes batch_summary.csv in out_dir after
    every item, so it is current even if the batch is stopped."""
    from .pipeline import Cancelled, run_tracking
    progress = progress or (lambda f, m: None)
    cancel = cancel or threading.Event()
    refs = None
    n = len(items)
    names = project.point_names
    summary = os.path.join(out_dir, "batch_summary.csv")
    for k, it in enumerate(items):
        if cancel.is_set():
            raise Cancelled()
        if it.status == "tracked":
            continue
        if it.status == "pending":
            refs = refs or references(project)
            progress(k / n, f"{it.label}: finding the points")
            locate(project, it, refs)
        if it.status == "failed" or (it.status == "review" and not track_review):
            write_summary(summary, items, names)
            continue
        p = item_project(project, it)
        it.run_dir = os.path.join(out_dir, f"{k + 1:03d}_{it.label}")
        sub = lambda f, m, k=k, it=it: progress((k + f) / n, f"{it.label} ({k + 1}/{n}): {m}")  # noqa: E731
        try:
            R = run_tracking(p.jobs(), copy.deepcopy(p.run_settings), it.run_dir, p.calibration if p.stereo else None,
                             p.output_frame, sub, cancel, scale=p.scale_calibration if p.single_camera else None)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001  (one bad video must not stop the batch)
            it.status, it.message = "failed", f"{type(e).__name__}: {e}"
            write_summary(summary, items, names)
            continue
        rates = [100 * np.mean(np.isfinite(c.X[c.flag[:, 0] != 8])) for c in R.cams]
        it.tracked_pct = float(np.min(rates)) if rates else float("nan")
        it.status = "tracked"
        write_summary(summary, items, names)
    progress(1.0, "Batch done")
    return items
