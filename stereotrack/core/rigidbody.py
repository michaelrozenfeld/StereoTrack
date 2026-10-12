"""End-effector (rigid body) analysis: TM_Step3_VolumeDeviation.m / mk05.

    centroid  = mean of the three triangulated points
    normal    = cross(P2 - P1, P3 - P1), flipped toward +Z
    deviation = angle between the normal and a reference ("initial" = mean
                normal of the first frames, or a global axis)
    volume    = alpha shape of the centroid path
Frames where any of the three points is missing in either camera are excluded.
"""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass, field

import numpy as np

from .alphashape import AlphaShape3D
from .calibration import OutputFrame


@dataclass
class RigidBodySettings:
    points: list[str]                         # exactly three
    reference: str = "initial"                # 'initial' | 'X' | 'Y' | 'Z'
    baseline_frames: int = 10
    alpha: float | None = 2000.0              # None = automatic (critical alpha)
    arrow_length: float = 5.0
    overlay_videos: bool = False
    output_frame: OutputFrame | None = None   # None = the run's


@dataclass
class RigidBodyResult:
    frames: np.ndarray
    time: np.ndarray
    P: np.ndarray                 # (n, 3 points, 3)
    centroid: np.ndarray
    normals: np.ndarray
    deviation_deg: np.ndarray
    reference: np.ndarray
    reference_text: str
    volume: float
    alpha: float
    n_excluded: int
    warnings: list[str] = field(default_factory=list)
    out_dir: str = ""
    shape: AlphaShape3D | None = None

    @property
    def avg_deviation(self) -> float:
        return float(np.mean(self.deviation_deg)) if self.deviation_deg.size else float("nan")

    @property
    def peak_deviation(self) -> float:
        return float(np.max(self.deviation_deg)) if self.deviation_deg.size else float("nan")

    @property
    def peak_frame(self) -> int:
        return int(self.frames[int(np.argmax(self.deviation_deg))]) if self.deviation_deg.size else -1


def compute(R, s: RigidBodySettings) -> RigidBodyResult:
    if len(s.points) != 3:
        raise ValueError("Select exactly three points for the end-effector plane.")
    cal = R.calibration_object()
    if cal is None or len(R.cams) != 2:
        raise ValueError("The rigid-body analysis needs two cameras and a stereo calibration.")
    of = s.output_frame or OutputFrame.from_dict(R.output_frame)
    sel = [R.point_names.index(p) for p in s.points]
    n = R.n_common
    px = np.full((n, 2, 3, 2), np.nan)       # frame, [x y], point, camera
    for ci, c in enumerate(R.cams):
        X, Y = c.xy(R.use_filled)
        px[:, 0, :, ci] = X[:n, sel]
        px[:, 1, :, ci] = Y[:n, sel]
    valid = np.all(np.isfinite(px), axis=(1, 2, 3))
    if not valid.any():
        raise ValueError("No frame has all three points tracked in both cameras.")
    P = np.zeros((int(valid.sum()), 3, 3))
    for j in range(3):
        W, _ = cal.triangulate(px[valid, :, j, 0], px[valid, :, j, 1])   # raw pixels, exactly as mk04
        P[:, j] = of.from_camera(W)
    frames = np.flatnonzero(valid)
    rate = R.cams[0].record_rate_hz
    P1, P2, P3 = P[:, 0], P[:, 1], P[:, 2]
    centroid = (P1 + P2 + P3) / 3
    nrm = np.cross(P2 - P1, P3 - P1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm[nrm[:, 2] < 0] *= -1            # a plane normal has two signs; keep +Z
    ref_mode = s.reference.upper()
    if ref_mode == "INITIAL":
        nb = int(min(max(s.baseline_frames, 1), len(nrm)))
        ref = nrm[:nb].mean(axis=0)
        ref /= np.linalg.norm(ref)
        ref_text = f"initial-state mean normal ({nb} frames)"
    else:
        ref = np.array([ref_mode == a for a in "XYZ"], float)
        ref_text = f"global +{ref_mode} axis"
    dev = np.degrees(np.arccos(np.clip(nrm @ ref, -1, 1)))
    warnings = []
    shape, vol, alpha = None, float("nan"), float("nan")
    if len(centroid) < 4:
        warnings.append("Fewer than 4 frames: workspace volume not computed.")
    else:
        shape = AlphaShape3D(centroid, s.alpha)
        vol, alpha = shape.volume(), shape.alpha
        if vol == 0:
            warnings.append("Workspace volume is 0: the centroid path does not enclose a volume with this alpha "
                            "(e.g. a planar or 1D motion).")
    n_ex = n - int(valid.sum())
    if n_ex:
        warnings.append(f"{n_ex} of {n} frames excluded because a point was not tracked in both cameras.")
    return RigidBodyResult(frames=frames, time=frames / rate, P=P, centroid=centroid, normals=nrm, deviation_deg=dev,
                           reference=ref, reference_text=ref_text, volume=vol, alpha=alpha, n_excluded=n_ex,
                           warnings=warnings, shape=shape)


def run(R, s: RigidBodySettings, progress=None, cancel=None) -> RigidBodyResult:
    """Compute and write <run>/analyses/VOLandDEV_<timestamp>/ (mk05 names)."""
    res = compute(R, s)
    ts = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = os.path.join(R.run_dir, "analyses", "VOLandDEV_" + ts)
    os.makedirs(out, exist_ok=True)
    res.out_dir = out
    base = os.path.join(out, "VOLandDEV_" + ts)
    cols = ["Frame", "Time_s"] + [f"Point{i}_{a}" for i in (1, 2, 3) for a in "XYZ"] + \
           ["Centroid_X", "Centroid_Y", "Centroid_Z", "Normal_X", "Normal_Y", "Normal_Z", "Deviation_deg"]
    data = np.column_stack([res.frames, res.time, res.P.reshape(len(res.frames), 9), res.centroid, res.normals, res.deviation_deg])
    from .reconstruct import write_csv
    write_csv(base + ".csv", cols, data)
    from scipy.io import savemat
    of = s.output_frame or OutputFrame.from_dict(R.output_frame)
    savemat(base + ".mat", {
        "results": {c: data[:, i] for i, c in enumerate(cols)}, "centroid": res.centroid, "normalsUnit": res.normals,
        "deviation_deg": res.deviation_deg, "workspaceVolume": res.volume,
        "runInfo": {"scriptName": "StereoTrack rigid body (TM_Step3_VolumeDeviation)", "runFolder": R.run_dir,
                    "calibrationFile": (R.calibration or {}).get("source", ""),
                    "tracks": R.params.get("exportTracks", "Raw"), "featureNames": np.array(s.points, dtype=object),
                    "recordRateHz": R.cams[0].record_rate_hz, "outputRotationAxis": of.rotation_axis,
                    "outputRotationDeg": of.rotation_deg, "alphaValue": np.nan if s.alpha is None else s.alpha,
                    "alphaUsed": res.alpha, "workspaceVolume": res.volume, "avgDeviation_deg": res.avg_deviation,
                    "peakDeviation_deg": res.peak_deviation, "deviationReferenceMode": s.reference,
                    "initialBaselineFrames": s.baseline_frames, "deviationReference": res.reference,
                    "referenceDescription": res.reference_text, "framesUsed": len(res.frames),
                    "framesExcluded": res.n_excluded, "warnings": np.array(res.warnings or [""], dtype=object)},
    }, long_field_names=True, do_compression=True)
    save_figures(out, res, units=(R.calibration or {}).get("units", "mm"))
    if s.overlay_videos:
        cal = R.calibration_object()
        for ci, c in enumerate(R.cams):
            if cancel is not None and cancel.is_set():
                break
            write_normal_overlay(os.path.join(out, f"Cam{c.camera}_normalOverlay.mp4"), c, cal, of, R, s, res,
                                 (lambda f, m, ci=ci: progress((ci + f) / 2, m)) if progress else None, cancel)
    units = (R.calibration or {}).get("units", "mm")
    L = [f"StereoTrack rigid-body summary, {_dt.datetime.now():%Y-%m-%d %H:%M:%S}", "",
         "Run           : " + R.run_dir,
         "Calibration   : " + str((R.calibration or {}).get("source", "")),
         f"Tracks        : {R.params.get('exportTracks', 'Raw')} (as exported by the run)",
         "EE points     : " + ", ".join(s.points),
         f"Frames        : {len(res.frames)} used, {res.n_excluded} excluded (a point not tracked in both cameras)",
         f"XYZ frame     : Y -> -Y {'on' if of.flip_y else 'off'}, then rotation {of.rotation_axis} {of.rotation_deg:g} deg, {units}",
         "", "EE ANGULAR DEVIATION",
         "  Reference   : " + res.reference_text,
         f"  Average     : {res.avg_deviation:.4f} deg",
         f"  Peak        : {res.peak_deviation:.4f} deg (frame {res.peak_frame})",
         "", "WORKSPACE (alpha shape of the centroid path)",
         f"  Volume      : {res.volume:.6g} {units}^3",
         f"  Alpha       : {res.alpha:.6g}" + ("  (automatic: critical alpha enclosing all points)" if s.alpha is None else ""),
         "", "WARNINGS"]
    L += ["  none"] if not res.warnings else ["  - " + w for w in res.warnings]
    with open(os.path.join(out, "VOLandDEV_Summary.txt"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(L) + "\n")
    return res


def save_figures(out, res: RigidBodyResult, units="mm"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .qcplots import _equal_3d
    rec = {"X": res.centroid[:, 0], "Y": res.centroid[:, 1], "Z": res.centroid[:, 2]}

    def lab(ax, title):
        ax.set_xlabel(f"X ({units})"); ax.set_ylabel(f"Y ({units})"); ax.set_zlabel(f"Z ({units})")
        ax.set_title(title); _equal_3d(ax, [rec])

    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot(*res.centroid.T, lw=1.2); lab(ax, "End-effector centroid trajectory")
    fig.savefig(os.path.join(out, "Centroid_Trajectory.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(res.time, res.deviation_deg, lw=1.2); ax.grid(True, alpha=0.3)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Deviation (deg)")
    ax.set_title(f"EE angular deviation: avg {res.avg_deviation:.3f} deg, peak {res.peak_deviation:.3f} deg")
    fig.savefig(os.path.join(out, "Angular_Deviation_vs_Time.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot(*res.centroid.T, lw=1.0)
    step = max(1, len(res.centroid) // 400)
    c, nn = res.centroid[::step], res.normals[::step]
    ax.quiver(c[:, 0], c[:, 1], c[:, 2], nn[:, 0], nn[:, 1], nn[:, 2], length=1.0, lw=0.6, color="tab:orange")
    lab(ax, "End-effector centroid and surface normals")
    fig.savefig(os.path.join(out, "Centroid_Normals.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

    if res.shape is not None and np.isfinite(res.volume):
        fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
        F = res.shape.boundary_faces()
        if len(F):
            ax.plot_trisurf(res.shape.points[:, 0], res.shape.points[:, 1], res.shape.points[:, 2], triangles=F,
                            alpha=0.45, color="tab:blue", edgecolor="none")
        ax.scatter(*res.centroid.T, s=2, c="k")
        lab(ax, f"Centroid workspace volume = {res.volume:.6g} {units}^3")
        fig.savefig(os.path.join(out, "Workspace_AlphaShape.png"), dpi=300, bbox_inches="tight"); plt.close(fig)


def write_normal_overlay(path, cam, cal, of, R, s, res, progress=None, cancel=None):
    """Whole video; on analysed frames, the tracked triangle, the 3D centroid
    and the EE normal projected into this camera, and the deviation."""
    from .overlays import GREEN, RED, YELLOW, VideoWriter, draw_circle, draw_line, draw_plus, draw_text
    from .video import iter_frames, probe
    info = probe(cam.video_path)
    sel = [R.point_names.index(p) for p in s.points]
    X, Y = cam.xy(R.use_filled)
    start = cal.project(of.to_camera(res.centroid), cam.camera)
    end = cal.project(of.to_camera(res.centroid + res.normals * s.arrow_length), cam.camera)
    row = -np.ones(cam.n_frames + 1, int)
    row[res.frames] = np.arange(len(res.frames))
    with VideoWriter(path, info.fps or 30, (info.width, info.height)) as vw:
        for k, img in iter_frames(cam.video_path, 0, cam.n_frames):
            if cancel is not None and cancel.is_set():
                return
            r = row[k] if k < len(row) else -1
            if r >= 0:
                q = np.column_stack([X[k, sel], Y[k, sel]])
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    draw_line(img, q[a], q[b], YELLOW, 2)
                for j in range(3):
                    draw_circle(img, q[j], 8, RED, 2)
                    draw_text(img, (q[j, 0] + 8, q[j, 1] - 8), s.points[j], scale=0.6, box_alpha=0.5)
                draw_line(img, start[r], end[r], GREEN, 4)
                draw_plus(img, start[r], GREEN, 10, 2)
                draw_text(img, (20, 20), f"EE deviation: {res.deviation_deg[r]:.2f} deg", scale=0.9, thickness=2, box_alpha=0.65)
            vw.write(img)
            if progress and k % 50 == 0:
                progress(k / max(cam.n_frames, 1), f"Camera {cam.camera} normal overlay: frame {k}")
