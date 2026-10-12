"""Multi-feature stereo 3D reconstruction (reconstruct3D_stereoReconstruct_mk04.m).

Each point is reconstructed independently from the frames where both cameras
have it: triangulate(raw pixels), Y -> -Y, then the output rotation. Frames
missing for one point stay NaN in the combined table instead of deleting the
other points' rows.
"""
from __future__ import annotations

import datetime as _dt
import os

import numpy as np

from .calibration import OutputFrame, StereoCalibration


def compute_3d(R, cal: StereoCalibration | None = None, output_frame: OutputFrame | None = None,
               filled: bool | None = None) -> dict:
    """{name: dict(frame, time, cam1_x, cam1_y, cam2_x, cam2_y, X, Y, Z)} using
    the tracks the run exported (raw or gap-filled) unless filled is given."""
    cal = cal or R.calibration_object()
    if cal is None or len(R.cams) != 2:
        raise ValueError("3D reconstruction needs two cameras and a stereo calibration.")
    of = output_frame or OutputFrame.from_dict(R.output_frame)
    use_filled = R.use_filled if filled is None else filled
    c1, c2 = R.cams
    X1, Y1 = c1.xy(use_filled)
    X2, Y2 = c2.xy(use_filled)
    n = R.n_common
    rate = c1.record_rate_hz
    out = {}
    for m, name in enumerate(R.point_names):
        p1 = np.column_stack([X1[:n, m], Y1[:n, m]])
        p2 = np.column_stack([X2[:n, m], Y2[:n, m]])
        ok = np.all(np.isfinite(np.hstack([p1, p2])), axis=1)
        frames = np.flatnonzero(ok)
        if frames.size:
            W, _ = cal.triangulate(p1[ok], p2[ok])
            P = of.from_camera(W)
        else:
            P = np.zeros((0, 3))
        out[name] = {"frame": frames, "time": frames / rate, "cam1_x": p1[ok, 0], "cam1_y": p1[ok, 1],
                     "cam2_x": p2[ok, 0], "cam2_y": p2[ok, 1], "X": P[:, 0], "Y": P[:, 1], "Z": P[:, 2],
                     "recordRateHz": rate}
    return out


def combined_table(recon: dict) -> tuple[list[str], np.ndarray]:
    """mk04's results table over the union of frames (NaN where a point is missing)."""
    names = list(recon)
    frames = np.unique(np.concatenate([recon[n]["frame"] for n in names])) if names else np.zeros(0, int)
    rate = recon[names[0]]["recordRateHz"] if names else 1.0
    cols = ["Frame", "Time_s"]
    data = [frames.astype(float), frames / rate]
    pos = {f: i for i, f in enumerate(frames)}
    for n in names:
        r = recon[n]
        idx = np.array([pos[f] for f in r["frame"]], int)
        for key, label in (("cam1_x", "_Cam1_X_px"), ("cam1_y", "_Cam1_Y_px"), ("cam2_x", "_Cam2_X_px"),
                           ("cam2_y", "_Cam2_Y_px"), ("X", "_X"), ("Y", "_Y"), ("Z", "_Z")):
            col = np.full(frames.size, np.nan)
            col[idx] = r[key]
            cols.append(n + label)
            data.append(col)
    return cols, np.column_stack(data) if data else np.zeros((0, 0))


def write_csv(path: str, cols: list[str], data: np.ndarray, int_cols=("Frame",)):
    ints = {i for i, c in enumerate(cols) if c in int_cols}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(cols) + "\n")
        for row in data:
            f.write(",".join(("NaN" if not np.isfinite(v) else (f"{int(v)}" if i in ints else f"{v:.15g}"))
                             for i, v in enumerate(row)) + "\n")


def reconstruct_run(R, output_frame: OutputFrame | None = None, filled: bool | None = None,
                    out_dir: str | None = None, figures: bool = True) -> str:
    """Write <run>/analyses/3DRecon_<timestamp>/ with CSV, MAT and figures."""
    of = output_frame or OutputFrame.from_dict(R.output_frame)
    recon = compute_3d(R, output_frame=of, filled=filled)
    ts = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = out_dir or os.path.join(R.run_dir, "analyses", "3DRecon_" + ts)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, "3DRecon_" + ts)
    cols, data = combined_table(recon)
    write_csv(base + ".csv", cols, data)
    cal = R.calibration_object()
    units = cal.units if cal else "mm"
    from scipy.io import savemat
    savemat(base + ".mat", {
        "results": {c: data[:, i] for i, c in enumerate(cols)},
        "recon": {n: {k: v for k, v in r.items()} for n, r in recon.items()},
        "runInfo": {"software": R.software, "timestamp": ts, "runFolder": R.run_dir,
                    "calibrationFile": (R.calibration or {}).get("source", ""), "outputUnits": units,
                    "outputFlipY": of.flip_y, "outputRotationAxis": of.rotation_axis, "outputRotationDeg": of.rotation_deg,
                    "tracks": "Gap-filled" if (R.use_filled if filled is None else filled) else "Raw"},
    }, long_field_names=True, do_compression=True)
    if figures:
        from .qcplots import save_3d_figures
        save_3d_figures(out_dir, recon, units)
    return out_dir
