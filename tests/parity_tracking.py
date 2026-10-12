"""MATLAB parity check: re-track a camera with the config stored in a
TMResults.mat and compare frame by frame with MATLAB's output.

    python tests/parity_tracking.py <TMResults.mat> <video> <camera 1|2> [max_frames]
"""
from __future__ import annotations

import sys
import time

import numpy as np

from stereotrack.core import matlab_io as mio
from stereotrack.core.tracker import CameraConfig, TrackParams, initial_state, make_templates, track_frame
from stereotrack.core.video import iter_frames


def config_from_matlab(c: dict) -> CameraConfig:
    return CameraConfig(camera=c["camera"], point_names=c["pointNames"], point_type=c["pointType"],
                        size_px=c["sizePx"], feature_template_px=c["featureTemplatePx"],
                        initial_xy=c["initialXY"], params=TrackParams.from_dict(c["params"]))


def run(results_path, video, cam, max_frames=None, use_matlab_templates=False):
    R = mio.load_tmresults(results_path)
    c = R["config"][cam - 1]
    cfg = config_from_matlab(c)
    ref = R["cam"][cam - 1]
    n = ref["nFrames"] if max_frames is None else min(max_frames, ref["nFrames"])
    M = cfg.M
    X = np.full((n, M), np.nan); Y = X.copy(); peak = X.copy(); flag = np.zeros((n, M), np.uint8)
    src = flag.copy()
    st = None
    t0 = time.time()
    for k, frame in iter_frames(video, 0, n):
        if k == 0:
            if use_matlab_templates:
                cfg.templates, cfg.anchors = c["templates"], c["anchors"]
            else:
                assert make_templates(cfg, frame)
            st = initial_state(cfg)
        st, o = track_frame(st, frame, k + 1, cfg)
        X[k], Y[k], peak[k], flag[k], src[k] = o.xy[:, 0], o.xy[:, 1], o.peak, o.flag, o.src
    dt = time.time() - t0
    print(f"{n} frames, {M} points in {dt:.1f} s ({1000 * dt / n:.1f} ms/frame)")
    for m in range(M):
        rx, ry = ref["X"][:n, m], ref["Y"][:n, m]
        both = np.isfinite(rx) & np.isfinite(X[:, m])
        d = np.hypot(X[both, m] - rx[both], Y[both, m] - ry[both])
        nan_mismatch = int(np.sum(np.isfinite(rx) != np.isfinite(X[:, m])))
        fl = int(np.sum(ref["flag"][:n, m] != flag[:, m]))
        sr = int(np.sum(ref["templateSource"][:n, m] != src[:, m]))
        dp = np.nanmax(np.abs(peak[:, m] - ref["peakNCC"][:n, m]))
        print(f"  {cfg.point_names[m]:>14}: tracked {np.isfinite(X[:, m]).mean() * 100:6.2f}% (MATLAB "
              f"{np.isfinite(rx).mean() * 100:6.2f}%)  |dxy| median {np.median(d):.4f} rms {np.sqrt(np.mean(d ** 2)):.4f} "
              f"max {d.max():.4f} px  NaN mismatch {nan_mismatch}  flag mismatch {fl}  source mismatch {sr}  max|dNCC| {dp:.2e}")
    return X, Y, flag, ref


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], int(a[2]), int(a[3]) if len(a) > 3 else None, use_matlab_templates="--mt" in a)
