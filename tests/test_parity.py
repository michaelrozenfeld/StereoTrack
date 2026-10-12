"""MATLAB parity regression: re-track the lab's stored MATLAB runs and compare
frame by frame (README "Verification"). Tolerances come from the measured
agreement; remaining differences are due to the video decoder's colour
conversion (a gain/offset of about one grey level), which can flip decisions
that sit exactly on a threshold.

Slow (about 2-3 minutes); skip with  pytest -m "not slow".
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from conftest import DELTA_RESULTS, LAB, LINEAR_RESULTS, needs_lab

pytestmark = [pytest.mark.slow, needs_lab]

VIDEOS = {
    LINEAR_RESULTS: [f"{LAB}/Linear stage tracking/10mm/Cam1_10mm_Round2.mp4",
                     f"{LAB}/Linear stage tracking/10mm/Cam2_10mm_Round2.mp4"],
    DELTA_RESULTS: [f"{LAB}/Tracking/Test Videos/cam1video4.mp4", f"{LAB}/Tracking/Test Videos/cam2video4.mp4"],
}

# (results, camera): max flag mismatches, max template-source mismatches, max median |dxy| px, max 99th pct |dxy| px
CASES = [
    (LINEAR_RESULTS, 1, 0, 0, 0.02, 0.10),
    (LINEAR_RESULTS, 2, 0, 0, 0.02, 0.10),
    (DELTA_RESULTS, 1, 2, 2, 0.02, 0.6),
    (DELTA_RESULTS, 2, 3, 12, 0.04, 1.0),
]


def _track(results_path, cam):
    from stereotrack.core import matlab_io as mio
    from stereotrack.core.tracker import CameraConfig, TrackParams, initial_state, make_templates, track_frame
    from stereotrack.core.video import iter_frames
    R = mio.load_tmresults(results_path)
    c = R["config"][cam - 1]
    cfg = CameraConfig(camera=cam, point_names=c["pointNames"], point_type=c["pointType"], size_px=c["sizePx"],
                       feature_template_px=c["featureTemplatePx"], initial_xy=c["initialXY"],
                       params=TrackParams.from_dict(c["params"]))
    ref = R["cam"][cam - 1]
    n, M = ref["nFrames"], cfg.M
    X = np.full((n, M), np.nan)
    Y = X.copy()
    flag = np.zeros((n, M), np.uint8)
    src = flag.copy()
    st = None
    for k, frame in iter_frames(VIDEOS[results_path][cam - 1], 0, n):
        if k == 0:
            assert make_templates(cfg, frame)
            st = initial_state(cfg)
        st, o = track_frame(st, frame, k + 1, cfg)
        X[k], Y[k], flag[k], src[k] = o.xy[:, 0], o.xy[:, 1], o.flag, o.src
    return X, Y, flag, src, ref


@pytest.mark.parametrize("results_path,cam,max_flag,max_src,max_med,max_p99", CASES,
                         ids=["linear-cam1", "linear-cam2", "delta-cam1", "delta-cam2"])
def test_tracking_matches_matlab(results_path, cam, max_flag, max_src, max_med, max_p99):
    X, Y, flag, src, ref = _track(results_path, cam)
    n = X.shape[0]
    rx, ry = ref["X"][:n], ref["Y"][:n]
    assert np.array_equal(np.isfinite(X), np.isfinite(rx)), "frames with/without a position differ from MATLAB"
    assert int(np.sum(flag != ref["flag"][:n])) <= max_flag
    assert int(np.sum(src != ref["templateSource"][:n])) <= max_src
    ok = np.isfinite(rx)
    d = np.hypot(X[ok] - rx[ok], Y[ok] - ry[ok])
    assert np.median(d) <= max_med, f"median {np.median(d):.4f} px"
    assert np.percentile(d, 99) <= max_p99, f"99th percentile {np.percentile(d, 99):.4f} px"


def test_stereo_and_3d_match_matlab_exactly():
    import csv
    import glob
    from stereotrack.core import matlab_io as mio
    from stereotrack.core.calibration import OutputFrame, StereoCalibration
    cal = StereoCalibration.load(f"{LAB}/Linear stage tracking/FinalStereoCalibration.mat")
    R = mio.load_tmresults(LINEAR_RESULTS)
    p1 = np.c_[R["cam"][0]["X"][:, 0], R["cam"][0]["Y"][:, 0]]
    p2 = np.c_[R["cam"][1]["X"][:, 0], R["cam"][1]["Y"][:, 0]]
    assert np.max(np.abs(cal.epipolar_distance(p1, p2) - R["epipolarPx"][:, 0])) < 1e-6
    assert np.max(np.abs(cal.triangulate(p1, p2)[1] - R["reprojectionPx"][:, 0])) < 1e-6
    f = glob.glob(f"{LAB}/Linear stage tracking/10mm/MANUAL TRACKING/3DReconstruction_*/*.csv")[0]
    rows = list(csv.reader(open(f)))
    a = np.array(rows[1:], float)
    W, _ = cal.triangulate(a[:, 2:4], a[:, 4:6])
    assert np.nanmax(np.abs(OutputFrame().from_camera(W) - a[:, 6:9])) < 1e-6


def test_txt_export_byte_identical(tmp_path):
    from stereotrack.core import matlab_io as mio
    from stereotrack.core.proanalyst import write_txt
    R = mio.load_tmresults(LINEAR_RESULTS)
    c = R["config"][0]
    out = tmp_path / "Cam1_Tracked_Point.txt"
    write_txt(str(out), c["videoPath"], c["recordRateHz"], "Tracked_Point", R["cam"][0]["X"][:, 0], R["cam"][0]["Y"][:, 0])
    ref = open(os.path.join(os.path.dirname(LINEAR_RESULTS), "ProAnalystTXT_raw", "Cam1_Tracked_Point.txt"), "rb").read()
    assert out.read_bytes().split(b"\r\n")[2:] == ref.split(b"\r\n")[2:]    # all but the date/time lines


def test_rigid_body_matches_stored_matlab_analysis():
    import csv
    import glob
    from stereotrack.core.alphashape import AlphaShape3D
    f = glob.glob(f"{LAB}/Tracking/Test Videos/TMRun_2026-09-25_14-04-27/VOLandDEV_*/*.csv")[0]
    rows = list(csv.DictReader(open(f)))
    col = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
    P = [np.c_[col(f"Point{i}_X"), col(f"Point{i}_Y"), col(f"Point{i}_Z")] for i in (1, 2, 3)]
    n = np.cross(P[1] - P[0], P[2] - P[0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n[n[:, 2] < 0] *= -1
    ref = n[:10].mean(0)
    ref /= np.linalg.norm(ref)
    dev = np.degrees(np.arccos(np.clip(n @ ref, -1, 1)))
    assert np.max(np.abs(dev - col("Deviation_deg"))) < 1e-6
    C = np.c_[col("Centroid_X"), col("Centroid_Y"), col("Centroid_Z")]
    assert AlphaShape3D(C, 2000).volume() == pytest.approx(520.529, abs=1e-3)
    assert AlphaShape3D(C).volume() == pytest.approx(51.8, abs=0.05)
