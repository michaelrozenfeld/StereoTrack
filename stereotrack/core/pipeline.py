"""Unattended tracking of all cameras, stereo checks and exports
(TM_Step2_RunAll.m). Qt-free: the GUI and the CLI both call run_tracking."""
from __future__ import annotations

import datetime as _dt
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from . import __version__ as _core_version
from .calibration import OutputFrame, StereoCalibration
from .gapfill import fill_gaps
from .proanalyst import write_txt
from .results import CameraResult, RunResults
from .tracker import CameraConfig, initial_state, make_templates, track_frame
from .video import iter_frames, probe

SOFTWARE = f"StereoTrack {_core_version}"

ProgressFn = Callable[[float, str], None]


class Cancelled(Exception):
    pass


@dataclass
class CameraJob:
    camera: int
    video_path: str
    record_rate_hz: float
    config: CameraConfig


@dataclass
class RunSettings:
    exportTracks: str = "Raw"            # 'Raw' | 'Gap-filled'
    maxGap: int = 5
    epiThresholdPx: float = 5.0
    reprojThresholdPx: float = 2.0
    trackingVideos: bool = True
    flaggedVideo: bool = True
    flaggedCap: int = 1500
    qcFigures: bool = True
    videoQuality: str = "compact"        # 'compact' | 'h264'
    frameRange: tuple[int, int] | None = None   # inclusive, 0-based; None = whole video

    def to_dict(self):
        d = asdict(self)
        d["frameRange"] = list(self.frameRange) if self.frameRange else None
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "RunSettings":
        d = dict(d or {})
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        s = cls(**known)
        if s.frameRange:
            s.frameRange = (int(s.frameRange[0]), int(s.frameRange[1]))
        return s


def config_to_dict(cfg: CameraConfig) -> dict:
    return {"pointNames": list(cfg.point_names), "pointType": list(cfg.point_type),
            "sizePx": np.asarray(cfg.size_px, float).tolist(),
            "featureTemplatePx": [None if np.isnan(v) else float(v) for v in np.asarray(cfg.feature_template_px, float)],
            "initialXY": np.asarray(cfg.initial_xy, float).tolist(),
            "anchors": None if cfg.anchors is None else np.asarray(cfg.anchors, float).tolist(),
            "params": cfg.params.to_dict(), "startFrame": cfg.start_frame}


def track_camera(job: CameraJob, frame_range=None, progress: ProgressFn | None = None,
                 cancel: threading.Event | None = None, keep_first=True):
    """Track every point through one video, reading frames sequentially.
    Returns (CameraResult, start_frame_image)."""
    import copy
    cfg = copy.deepcopy(job.config)          # never modify the caller's config
    info = probe(job.video_path)
    start = frame_range[0] if frame_range else 0
    stop = frame_range[1] + 1 if frame_range else None
    cfg.start_frame = start
    n_est = max(info.frame_count, 1) + 2
    if stop is not None:
        n_est = stop
    res = CameraResult.empty(job.camera, job.video_path, job.record_rate_hz, n_est, cfg.M)
    st = None
    first = None
    k = -1
    t0 = time.time()
    for k, frame in iter_frames(job.video_path, 0, stop):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        if k >= res.X.shape[0]:
            _grow(res, k + 500)
        if k < start:
            res.flag[k] = 8
            continue
        if k == start:
            if not make_templates(cfg, frame):
                raise ValueError(f"Camera {job.camera}: a template leaves the frame or has no contrast on frame {start}. "
                                 "Place points further from the image border.")
            st = initial_state(cfg)
            if keep_first:
                first = frame.copy()
        st, o = track_frame(st, frame, k + 1, cfg)
        res.X[k], res.Y[k] = o.xy[:, 0], o.xy[:, 1]
        res.predX[k], res.predY[k] = o.pred[:, 0], o.pred[:, 1]
        res.searchHalfPx[k] = o.R
        res.peakNCC[k], res.peakMargin[k], res.predictionErrorPx[k] = o.peak, o.margin, o.resid
        res.templateSource[k], res.flag[k], res.originalTemplateScale[k] = o.src, o.flag, o.scale
        res.templateBox[k] = o.box
        if progress and k % 10 == 0:
            done = (k - start + 1) / max(n_est - start, 1)
            el = time.time() - t0
            eta = el / max(done, 1e-9) * (1 - done) if done > 0.02 else float("nan")
            progress(min(done, 1.0), f"Camera {job.camera}: frame {k} of ~{n_est - 1}"
                     + ("" if np.isnan(eta) else f"  ({eta:.0f} s left)"))
    n = k + 1
    if n <= start:
        raise ValueError(f"Camera {job.camera}: the video has only {n} frames; the start frame {start} is past its end.")
    res.truncate(n)
    res.config = config_to_dict(cfg)
    return res, first


def _grow(res: CameraResult, n: int):
    for name in ("X", "Y", "predX", "predY", "searchHalfPx", "peakNCC", "peakMargin", "predictionErrorPx",
                 "originalTemplateScale", "templateSource", "flag", "templateBox"):
        a = getattr(res, name)
        pad_shape = (n - a.shape[0],) + a.shape[1:]
        fill = 0 if a.dtype == np.uint8 else np.nan
        setattr(res, name, np.concatenate([a, np.full(pad_shape, fill, a.dtype)]))
    res.n_frames = n


def stereo_checks(R: RunResults, cal: StereoCalibration):
    """Epipolar distance and reprojection error (triangulate on raw pixels, as
    mk04) for every frame where both cameras tracked a point."""
    nC = R.n_common
    M = R.M
    epi = np.full((nC, M), np.nan)
    rep = np.full((nC, M), np.nan)
    c1, c2 = R.cams
    for m in range(M):
        p1 = np.column_stack([c1.X[:nC, m], c1.Y[:nC, m]])
        p2 = np.column_stack([c2.X[:nC, m], c2.Y[:nC, m]])
        ok = np.all(np.isfinite(np.hstack([p1, p2])), axis=1)
        if ok.any():
            epi[ok, m] = cal.epipolar_distance(p1[ok], p2[ok])
            _, rep[ok, m] = cal.triangulate(p1[ok], p2[ok])
    R.epipolarPx = epi
    R.reprojectionPx = rep
    with np.errstate(invalid="ignore"):
        R.epipolarFlag = epi > R.params["epiThresholdPx"]
        high = (rep > R.params["reprojThresholdPx"]).astype(float)
    R.reprojectionFlag = sustained(high, 3)


def sustained(high: np.ndarray, n: int = 3) -> np.ndarray:
    """MATLAB: conv2(double(conv2(high, ones(3,1), 'same') >= 3), ones(3,1), 'same') > 0
    = frames inside runs of at least n consecutive high frames."""
    k = np.ones(n)
    a = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, high) >= n
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, a.astype(float)) > 0


def flagged_frames(R: RunResults) -> np.ndarray:
    """Frames with any flag (including stereo flags), plus 5 frames of context."""
    N = max(c.n_frames for c in R.cams)
    flagged = np.zeros(N, bool)
    for c in R.cams:
        f = c.flag
        flagged[:c.n_frames] |= np.any((f > 0) & (f != 8), axis=1)
    if R.stereo:
        nC = R.epipolarFlag.shape[0]
        flagged[:nC] |= np.any(R.epipolarFlag | R.reprojectionFlag, axis=1)
    return np.flatnonzero(np.convolve(flagged.astype(float), np.ones(11), mode="same") > 0)


def _video_size(path):
    info = probe(path)
    return info.width, info.height


def write_scaled_tracks(R: RunResults, scale, filled: bool):
    """Tracks_<units>.csv for 2D runs: positions and displacement from the start
    position in real units (image axes: x right, y down, origin at the top-left
    pixel centre)."""
    from .reconstruct import write_csv
    u = scale.units
    k = scale.units_per_px
    for c in R.cams:
        X, Y = c.xy(filled)
        n = c.n_frames
        cols, data = ["Frame", "Time_s"], [np.arange(n), np.arange(n) / c.record_rate_hz]
        for m, name in enumerate(R.point_names):
            ok = np.flatnonzero(np.isfinite(X[:, m]))
            x0, y0 = (X[ok[0], m], Y[ok[0], m]) if ok.size else (np.nan, np.nan)
            cols += [f"{name}_x_{u}", f"{name}_y_{u}", f"{name}_dx_{u}", f"{name}_dy_{u}", f"{name}_displacement_{u}"]
            data += [X[:, m] * k, Y[:, m] * k, (X[:, m] - x0) * k, (Y[:, m] - y0) * k,
                     np.hypot(X[:, m] - x0, Y[:, m] - y0) * k]
        name = f"Tracks_{u}.csv" if len(R.cams) == 1 else f"Cam{c.camera}_Tracks_{u}.csv"
        write_csv(os.path.join(R.run_dir, name), cols, np.column_stack(data))


def make_run_dir(base: str) -> str:
    d = os.path.join(base, "Run_" + _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(d, exist_ok=False)
    return d


STATUS_FILE = "status.json"


def write_status(run_dir: str, status: str, message: str = ""):
    """status.json: 'running' while a run is in progress, then 'complete',
    'cancelled' or 'failed' (with the error)."""
    import json
    try:
        with open(os.path.join(run_dir, STATUS_FILE), "w", encoding="utf-8") as f:
            json.dump({"status": status, "message": message,
                       "time": _dt.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    except OSError:
        pass


def run_status(run_dir: str) -> str:
    """'complete', 'running', 'cancelled', 'failed', or 'missing'. Runs made
    before status files existed count as complete if their results exist."""
    import json
    try:
        with open(os.path.join(run_dir, STATUS_FILE), "r", encoding="utf-8") as f:
            return json.load(f).get("status", "missing")
    except (OSError, ValueError):
        return "complete" if os.path.isfile(os.path.join(run_dir, "run.json")) else "missing"


def run_tracking(jobs: list[CameraJob], settings: RunSettings, run_dir: str,
                 calibration: StereoCalibration | None = None, output_frame: OutputFrame | None = None,
                 progress: ProgressFn | None = None, cancel: threading.Event | None = None,
                 scale=None) -> RunResults:
    """Track, check, export. Writes into run_dir (created if needed) and marks
    the run's status.json complete, cancelled or failed."""
    os.makedirs(run_dir, exist_ok=True)
    write_status(run_dir, "running")
    try:
        R = _run_tracking(jobs, settings, run_dir, calibration, output_frame, progress, cancel, scale)
    except Cancelled:
        write_status(run_dir, "cancelled")
        raise
    except BaseException as e:
        write_status(run_dir, "failed", f"{type(e).__name__}: {e}")
        raise
    write_status(run_dir, "complete")
    return R


def _run_tracking(jobs, settings, run_dir, calibration, output_frame, progress, cancel, scale) -> RunResults:
    t_start = time.time()
    progress = progress or (lambda f, m: None)
    cancel = cancel or threading.Event()
    names = list(jobs[0].config.point_names)
    for j in jobs[1:]:
        if list(j.config.point_names) != names:
            raise ValueError("Point names or order differ between cameras.")
    if len(jobs) == 2 and abs(jobs[0].record_rate_hz - jobs[1].record_rate_hz) > 1e-9:
        raise ValueError(f"Record rates differ (Cam1 {jobs[0].record_rate_hz:g} Hz, Cam2 {jobs[1].record_rate_hz:g} Hz); "
                         "mk04 rejects such files.")
    os.makedirs(run_dir, exist_ok=True)
    use_filled = settings.exportTracks == "Gap-filled"
    txt_dir = os.path.join(run_dir, "ProAnalystTXT_filled" if use_filled else "ProAnalystTXT_raw")
    os.makedirs(txt_dir, exist_ok=True)

    # -- track each camera (in parallel) ----------------------------------------
    frac = [0.0] * len(jobs)
    msgs = [""] * len(jobs)
    lock = threading.Lock()
    w_track = 0.8 if settings.trackingVideos else 0.9

    def cam_progress(i):
        def f(x, m):
            with lock:
                frac[i], msgs[i] = x, m
                progress(w_track * sum(frac) / len(jobs), "   |   ".join(s for s in msgs if s))
        return f

    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = [ex.submit(track_camera, j, settings.frameRange, cam_progress(i), cancel) for i, j in enumerate(jobs)]
        outs = [f.result() for f in futs]
    cams = [o[0] for o in outs]
    first_frames = [o[1] for o in outs]
    warnings: list[str] = []
    N = [c.n_frames for c in cams]
    if len(cams) == 2 and N[0] != N[1]:
        warnings.append(f"Frame counts differ: Camera 1 has {N[0]} frames, Camera 2 has {N[1]}. Frame k is paired with "
                        f"frame k (hardware sync) and stereo checks use the first {min(N)} frames.")

    # -- gap filling (raw tracks are kept untouched) -------------------------------
    for c in cams:
        c.Xf = fill_gaps(c.X, settings.maxGap)
        c.Yf = fill_gaps(c.Y, settings.maxGap)
        c.interpolated = np.isnan(c.X) & ~np.isnan(c.Xf)

    params = settings.to_dict()
    R = RunResults(point_names=names, cams=cams, params=params,
                   calibration=calibration.to_dict() if calibration else None,
                   output_frame=(output_frame or OutputFrame()).to_dict(),
                   scale=scale.to_dict() if scale is not None else None,
                   created=_dt.datetime.now().isoformat(timespec="seconds"), run_dir=run_dir, txt_dir=txt_dir,
                   software=SOFTWARE)

    # -- stereo checks -------------------------------------------------------------
    progress(w_track + 0.01, "Stereo checks...")
    if calibration is not None and len(cams) == 2:
        stereo_checks(R, calibration)

    # -- export ProAnalyst-format TXT ---------------------------------------------
    stamp = _dt.datetime.now()
    for c in cams:
        X, Y = c.xy(use_filled)
        for m, name in enumerate(names):
            write_txt(os.path.join(txt_dir, f"Cam{c.camera}_{name}.txt"), c.video_path, c.record_rate_hz, name,
                      X[:, m], Y[:, m], stamp)

    if scale is not None:
        write_scaled_tracks(R, scale, use_filled)
        c0 = cams[0]
        if not scale.matches_video(*_video_size(c0.video_path)):
            warnings.append(f"The 2D scale calibration was made on {scale.image_size[1]}x{scale.image_size[0]} images but the "
                            "video has a different size: the scale does not apply. Calibrate again on this video.")

    # -- warnings from the tracking results ----------------------------------------
    for c in cams:
        analysed = c.flag != 8
        for m, name in enumerate(names):
            a = analysed[:, m]
            rate = 100 * np.mean(np.isfinite(c.X[a, m])) if a.any() else 0.0
            if rate < 95:
                warnings.append(f"Camera {c.camera} {name} tracked in only {rate:.1f}% of frames.")
    if R.stereo:
        for m, name in enumerate(names):
            e = R.epipolarPx[:, m]
            if np.isfinite(e).any() and np.nanmedian(e) > settings.epiThresholdPx:
                warnings.append(f"{name} median epipolar distance {np.nanmedian(e):.2f} px exceeds {settings.epiThresholdPx:.2f} px: "
                                "check point correspondence between cameras or the calibration.")
    from .overlays import long_path_warning
    lp = long_path_warning(os.path.join(run_dir, "Cam1_trackingOverlay.mp4"))
    if lp and settings.trackingVideos:
        warnings.append(lp)

    # -- videos ---------------------------------------------------------------------------
    keep = flagged_frames(R)
    if keep.size > settings.flaggedCap:
        warnings.append(f"{keep.size} frames are flagged or in context; the overlay video shows only the first {settings.flaggedCap}.")
        keep = keep[:settings.flaggedCap]
    R.warnings = warnings
    R.elapsed_s = time.time() - t_start
    R.save(run_dir)          # results are safe before the (slow) videos

    from .overlays import write_flagged_video, write_tracking_video
    vq = settings.videoQuality
    v0 = w_track + 0.02
    vids = []
    if settings.trackingVideos:
        vids += [("track", c) for c in cams]
    if settings.flaggedVideo and keep.size:
        vids.append(("flagged", None))
    span = (0.97 - v0) / max(len(vids), 1)
    for i, (kind, c) in enumerate(vids):
        if cancel.is_set():
            raise Cancelled()
        sub = lambda x, m, i=i: progress(v0 + span * (i + x), m)  # noqa: E731
        try:
            if kind == "track":
                write_tracking_video(os.path.join(run_dir, f"Cam{c.camera}_trackingOverlay.mp4"), c.video_path, c, names, sub, cancel,
                                     quality=vq)
            else:
                write_flagged_video(os.path.join(run_dir, "FlaggedSegments.mp4"), R, keep, sub, cancel, quality=vq)
        except IOError as e:
            R.warnings.append(str(e))

    # -- QC figures and summary ----------------------------------------------------------------
    progress(0.97, "Saving figures and summary...")
    if settings.qcFigures:
        from .qcplots import save_qc_figures
        save_qc_figures(run_dir, R, first_frames)
    from .summary import write_summary
    R.elapsed_s = time.time() - t_start
    R.save(run_dir)
    write_summary(os.path.join(run_dir, "RunSummary.txt"), R, SOFTWARE)
    progress(1.0, f"Done in {R.elapsed_s:.0f} s")
    return R
