"""Accuracy on a real project without ground truth: the tracked position is
compared with an independent centre estimate (disc fit, as used when points
are clicked) on every 5th frame. A tracker that drifts off the marker shows
up here even when it agrees with MATLAB.

    python tools/realcheck.py PROJECT.stproj [--frames N] [--cams 1,2]
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CASES = {
    "matlab, project settings": dict(robust=False),
    "robust, project settings": dict(robust=True),
    "matlab, MATLAB defaults": dict(robust=False, defaults=True),
    "robust, MATLAB defaults": dict(robust=True, defaults=True),
}


def run(project, cam, name, opts, n_frames):
    from stereotrack.core import tracker as T
    from stereotrack.core.discfit import fit_disc
    from stereotrack.core.project import Project
    from stereotrack.core.video import iter_frames
    p = Project.load(project)
    if opts.get("defaults"):
        p.params = T.TrackParams()
        p.search_factor = 0.4
        p.per_camera_params = None
        p.search_override_px = {}
    p.params.robust = opts["robust"]
    for q in (p.per_camera_params or {}).values():
        q.robust = opts["robust"]
    cfg = p.camera_config(cam)
    vid = p.cameras[cam - 1].video
    n = n_frames or p.cameras[cam - 1].frame_count
    X = np.full((n, cfg.M, 2), np.nan)
    dev = []
    for k, fr in iter_frames(vid, 0, n):
        if k == 0:
            T.make_templates(cfg, fr)
            st = T.initial_state(cfg)
        st, o = T.track_frame(st, fr, k + 1, cfg)
        X[k] = o.xy
        if k % 5 == 0:
            for i in range(cfg.M):
                if np.isfinite(o.xy[i]).all() and cfg.point_type[i] == "marker":
                    c, _, score = fit_disc(fr, o.xy[i], cfg.size_px[i])
                    if score > 0.6:
                        dev.append(np.hypot(*(o.xy[i] - c)) / cfg.size_px[i])
    dev = np.array(dev) if dev else np.array([np.nan])
    rate = np.isfinite(X[:, :, 0]).mean(axis=0) * 100
    return cam, name, rate, np.nanmedian(dev), np.nanpercentile(dev, 95), np.nanmax(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--cams", default="1,2")
    ap.add_argument("--cases", default=";".join(CASES), help="case names separated by ;")
    a = ap.parse_args()
    jobs = [(a.project, int(c), n, CASES[n], a.frames) for c in a.cams.split(",") for n in a.cases.split(";")]
    print("offset from the disc-fit centre, in marker diameters (median / 95th percentile / max)")
    with ProcessPoolExecutor(min(4, len(jobs))) as ex:
        for cam, name, rate, med, p95, mx in ex.map(run, *zip(*jobs)):
            print(f"cam{cam} {name:28s} tracked {' '.join(f'{r:5.1f}%' for r in rate)}   "
                  f"offset {med:.3f} / {p95:.3f} / {mx:.3f} D", flush=True)


if __name__ == "__main__":
    main()
