"""Unit tests and synthetic-video tests with known answers (README section 9)."""
from __future__ import annotations

import os

import numpy as np
import pytest

from stereotrack.core.discfit import fit_disc
from stereotrack.core.gapfill import fill_gaps, nan_runs
from stereotrack.core.imgproc import imresize, mround, regional_max
from stereotrack.core.ncc import match_template, subpixel_offset
from stereotrack.core.proanalyst import camera_from_filename, feature_from_filename, read_txt, write_txt
from stereotrack.core.tracker import CameraConfig, TrackParams, initial_state, make_templates, track_frame


# ---------------------------------------------------------------- primitives

def test_subpixel_worked_example():
    # Lecture notes 5.5: a=0.93, b=0.99, c=0.97 -> +0.254 Gaussian, +0.250 parabolic
    assert subpixel_offset(0.93, 0.99, 0.97, "Gaussian") == pytest.approx(0.254, abs=5e-4)
    assert subpixel_offset(0.93, 0.99, 0.97, "Parabolic") == pytest.approx(0.250, abs=1e-12)
    assert subpixel_offset(0.5, 0.4, 0.5, "Gaussian") == 0.0          # no peak: no refinement
    assert subpixel_offset(0.0, 0.5, 0.9, "Parabolic") == 0.5          # vertex beyond the pixel: clamped


def test_mround_half_away_from_zero():
    assert list(mround([0.5, 1.5, 2.5, -0.5])) == [1, 2, 3, -1]


def test_regional_max_plateaus():
    V = np.array([[1, 1, 1, 1],
                  [1, 3, 3, 1],
                  [1, 1, 1, 1],
                  [2, 1, 1, 5]], float)
    m = regional_max(V)
    assert m[1, 1] and m[1, 2] and m[3, 3] and m[3, 0]
    assert m.sum() == 4
    # a plateau touching a higher pixel is not a maximum
    W = np.array([[2, 2, 3]], float)
    assert regional_max(W).tolist() == [[False, False, True]]


def test_imresize_sizes_and_identity():
    a = np.random.default_rng(0).random((101, 101)).astype(np.float32)
    assert imresize(a, 1.02).shape == (104, 104)
    assert imresize(a, 0.98).shape == (99, 99)
    assert imresize(a, 1.0) is a
    c = np.full((21, 21), 0.7, np.float32)
    assert np.allclose(imresize(c, 0.9), 0.7, atol=1e-6)   # weights sum to one


def test_match_template_against_brute_force():
    rng = np.random.default_rng(1)
    img = (rng.random((80, 90)) * 255).astype(np.uint8)
    tpl = img[30:41, 40:51].astype(np.float32) / 255
    m = match_template(img, tpl, np.array([5.0, 5.0]), np.array([46.0, 36.0]), 6, None, 0, "Gaussian")
    # brute-force NCC at a few positions
    def ncc(r, c):
        p = img[r:r + 11, c:c + 11].astype(float) / 255
        t = tpl.astype(float)
        p, t = p - p.mean(), t - t.mean()
        return (p * t).sum() / np.sqrt((p * p).sum() * (t * t).sum())
    lo_c, lo_r = int(m.p0[0] - 5 - 1), int(m.p0[1] - 5 - 1)   # template top-left, 0-based
    for rr in range(0, m.V.shape[0], 3):
        for cc in range(0, m.V.shape[1], 3):
            assert m.V[rr, cc] == pytest.approx(ncc(lo_r + rr, lo_c + cc), abs=2e-5)
    assert m.peak == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(m.xy, [46.0, 36.0], atol=0.5)   # integer peak; noise makes the fit asymmetric


def test_gap_fill_rules():
    x = np.arange(30, dtype=float) ** 1.5
    z = x.copy()
    z[5:8] = np.nan        # 3-frame gap: filled
    z[12:20] = np.nan      # 8-frame gap: kept
    z[:2] = np.nan         # leading: never extrapolated
    f = fill_gaps(z, 5)
    assert np.all(np.isfinite(f[5:8])) and np.allclose(f[5:8], x[5:8], atol=0.05)
    assert np.all(np.isnan(f[12:20])) and np.all(np.isnan(f[:2]))
    assert nan_runs(np.isnan(z)).tolist() == [[0, 1], [5, 7], [12, 19]]


def test_txt_roundtrip(tmp_path):
    p = tmp_path / "Cam2_hornA.txt"
    x = np.array([1.5, np.nan, 3.25])
    write_txt(str(p), "C:\\v\\cam2.mp4", 100.11, "hornA", x, x + 1)
    raw = p.read_bytes()
    assert raw.count(b"\r\n") == 14 and b"NaN" in raw
    t = read_txt(str(p))
    assert t.rate_hz == pytest.approx(100.11) and t.feature == "hornA" and list(t.frame) == [0, 1, 2]
    assert np.isnan(t.x[1]) and t.x[2] == pytest.approx(3.25)
    assert camera_from_filename(str(p)) == 2
    assert feature_from_filename("Aug12DeltaTest2Cam1_hornA.txt", 1) == "hornA"


# ---------------------------------------------------------------- synthetic video

def render(shape, markers, oversample=8, bg=200, fg=30):
    """BGR frame with dark discs [(x, y, d), ...] in MATLAB pixel coordinates,
    antialiased by supersampling (exact area coverage up to 1/64 px)."""
    H, W = shape
    o = oversample
    ys = (np.arange(H * o) + 0.5) / o + 0.5    # sub-sample centres, MATLAB coordinates
    xs = (np.arange(W * o) + 0.5) / o + 0.5
    img = np.zeros((H, W))
    for (x, y, d) in markers:
        x0, x1 = int(max(0, (x - d) * o)), int(min(W * o, (x + d) * o))
        y0, y1 = int(max(0, (y - d) * o)), int(min(H * o, (y + d) * o))
        sub = (xs[None, x0:x1] - x) ** 2 + (ys[y0:y1, None] - y) ** 2 <= (d / 2) ** 2
        cov = np.zeros((H * o, W * o), bool)
        cov[y0:y1, x0:x1] = sub
        img = np.maximum(img, cov.reshape(H, o, W, o).mean(axis=(1, 3)))
    g = bg - (bg - fg) * img
    rng = np.random.default_rng(int(1000 * sum(m[0] + m[1] for m in markers)) % 2 ** 32)
    g = np.clip(np.round(g + rng.normal(0, 1.0, g.shape)), 0, 255).astype(np.uint8)
    return np.repeat(g[:, :, None], 3, axis=2)


def track_synthetic(paths, d, shape=(160, 220), params=None):
    """paths: (frames, M, 2) true positions. Returns tracked (frames, M, 2), flags."""
    n, M, _ = paths.shape
    frame0 = render(shape, [(p[0], p[1], d) for p in paths[0]])
    xy0 = np.array([fit_disc(frame0, p + 0.8, d)[0] for p in paths[0]])
    cfg = CameraConfig(camera=1, point_names=[f"p{i}" for i in range(M)], point_type=["marker"] * M,
                       size_px=np.full(M, float(d)), feature_template_px=np.full(M, np.nan), initial_xy=xy0,
                       params=params or TrackParams(searchHalfPx=max(5, round(0.4 * d))))
    assert make_templates(cfg, frame0)
    st = initial_state(cfg)
    out = np.full((n, M, 2), np.nan)
    flags = np.zeros((n, M), int)
    for k in range(n):
        fr = frame0 if k == 0 else render(shape, [(p[0], p[1], d) for p in paths[k] if np.isfinite(p[0])])
        st, o = track_frame(st, fr, k + 1, cfg)
        out[k], flags[k] = o.xy, o.flag
    return out, flags


@pytest.mark.parametrize("d", [12, 30])
def test_synthetic_accuracy(d):
    n = 40
    t = np.arange(n)
    path = np.stack([90 + 0.37 * t + 3 * np.sin(t / 6), 75 + 0.21 * t], axis=1)[:, None, :]
    out, flags = track_synthetic(path, d)
    err = np.linalg.norm(out[:, 0] - path[:, 0], axis=1)
    assert np.all(flags == 0)
    assert np.sqrt(np.mean(err ** 2)) < 0.06, err


def test_disc_fit_snaps_to_centre():
    fr = render((120, 120), [(60.3, 58.7, 30)])
    xy, dmeas, score = fit_disc(fr, (63, 61), 30)
    assert score > 0.9 and abs(dmeas - 30) <= 2
    assert np.linalg.norm(xy - [60.3, 58.7]) < 0.08


def test_no_pixel_locking_in_tenth_pixel_steps():
    n = 21
    path = np.stack([100 + 0.1 * np.arange(n), np.full(n, 80.0)], axis=1)[:, None, :]
    out, _ = track_synthetic(path, 20)
    steps = np.diff(out[:, 0, 0])
    assert abs(np.mean(steps) - 0.1) < 0.01 and np.std(steps) < 0.03


def test_two_markers_pass_without_swap():
    n = 40
    t = np.arange(n)
    a = np.stack([60 + 2.0 * t, np.full(n, 80.0)], axis=1)
    b = np.stack([150 - 2.0 * t, np.full(n, 80.0 + 22)], axis=1)       # 1.1 diameters apart at closest
    paths = np.stack([a, b], axis=1)
    out, flags = track_synthetic(paths, 20, shape=(170, 230))
    ok = np.isfinite(out[:, :, 0])
    err_a = np.linalg.norm(out[ok[:, 0], 0] - a[ok[:, 0]], axis=1)
    err_b = np.linalg.norm(out[ok[:, 1], 1] - b[ok[:, 1]], axis=1)
    assert err_a.max() < 1.0 and err_b.max() < 1.0      # no identity swap
    assert ok.mean() > 0.9


def test_occlusion_gives_nan_then_reacquires():
    n = 40
    t = np.arange(n)
    path = np.stack([70 + 1.0 * t, 80 + 0.5 * t], axis=1)
    hidden = (t >= 15) & (t < 22)
    p = path.copy()
    p[hidden] = np.nan
    out, flags = track_synthetic(p[:, None, :], 20)
    assert np.all(np.isnan(out[hidden, 0, 0]))
    assert flags[22, 0] == 2                                 # reacquired on the frame it reappears
    assert np.linalg.norm(out[22, 0] - path[22]) < 0.1


def test_scale_following_on_growing_marker():
    n = 30
    d = 20 * (1 + 0.3 * np.arange(n) / (n - 1))
    shape = (160, 200)
    frame0 = render(shape, [(100.2, 80.4, d[0])])
    xy0, _, _ = fit_disc(frame0, (101, 81), 20)
    cfg = CameraConfig(camera=1, point_names=["p"], point_type=["marker"], size_px=np.array([20.0]),
                       feature_template_px=np.array([np.nan]), initial_xy=xy0[None, :], params=TrackParams(searchHalfPx=8))
    make_templates(cfg, frame0)
    st = initial_state(cfg)
    errs = []
    for k in range(n):
        x, y = 100.2 + 0.3 * k, 80.4 + 0.2 * k
        st, o = track_frame(st, render(shape, [(x, y, d[k])]), k + 1, cfg)
        errs.append(np.linalg.norm(o.xy[0] - [x, y]))
    assert max(errs) < 0.2 and st.scale[0] > 1.15


@pytest.mark.skipif(not os.path.isfile("S:/LAB/Linear stage tracking/FinalStereoCalibration.mat"), reason="lab data not present")
def test_stereo_matches_matlab_values():
    from stereotrack.core import matlab_io as mio
    from stereotrack.core.calibration import StereoCalibration
    cal = StereoCalibration.load("S:/LAB/Linear stage tracking/FinalStereoCalibration.mat")
    R = mio.load_tmresults("S:/LAB/Linear stage tracking/10mm/TMRun_2026-10-10_13-53-55/TMResults.mat")
    p1 = np.c_[R["cam"][0]["X"][:200, 0], R["cam"][0]["Y"][:200, 0]]
    p2 = np.c_[R["cam"][1]["X"][:200, 0], R["cam"][1]["Y"][:200, 0]]
    assert np.allclose(cal.epipolar_distance(p1, p2), R["epipolarPx"][:200, 0], atol=1e-6)
    assert np.allclose(cal.triangulate(p1, p2)[1], R["reprojectionPx"][:200, 0], atol=1e-6)


# ---------------------------------------------------------------- robust prediction (option, off by default)

def _track_path(path, d, params, shape=(200, 260)):
    """Track a single marker along path ((n, 2), NaN = hidden). Returns (xy, flags)."""
    n = len(path)
    frame0 = render(shape, [(path[0, 0], path[0, 1], d)])
    xy0 = fit_disc(frame0, path[0] + 0.7, d)[0]
    cfg = CameraConfig(camera=1, point_names=["p"], point_type=["marker"], size_px=np.array([float(d)]),
                       feature_template_px=np.array([np.nan]), initial_xy=xy0[None, :], params=params)
    make_templates(cfg, frame0)
    st = initial_state(cfg)
    out = np.full((n, 2), np.nan)
    flags = np.zeros(n, int)
    for k in range(n):
        p = path[k]
        fr = frame0 if k == 0 else render(shape, [(p[0], p[1], d)] if np.isfinite(p[0]) else [])
        st, o = track_frame(st, fr, k + 1, cfg)
        out[k], flags[k] = o.xy[0], o.flag[0]
    return out, flags


def _jerk_path():
    """Slow drift, a 14 px jerk in one frame, a 10 px rebound, then drift on
    (the motion of the delta's end effector at frame 1319 of video4)."""
    pos = [np.array([80.0, 100.0])]
    for k in range(1, 40):
        step = np.array([0.4, 0.2])
        if k == 20:
            step = np.array([14.0, -2.0])
        elif k == 21:
            step = np.array([-10.0, 1.5])
        pos.append(pos[-1] + step)
    return np.array(pos)


def test_jerk_with_rebound_matlab_mode_loses_robust_keeps():
    path = _jerk_path()
    matlab, _ = _track_path(path, 20, TrackParams(searchHalfPx=16))
    robust, flags = _track_path(path, 20, TrackParams(searchHalfPx=16, robust=True))
    assert np.isnan(matlab[25:]).all(), "expected MATLAB mode to lose the point after the rebound (known weakness)"
    assert np.isfinite(robust).all() and flags[20] == 1        # the jump frame is kept and flagged
    assert np.max(np.linalg.norm(robust - path, axis=1)) < 0.2


def test_all_points_lost_robust_search_keeps_growing():
    """A marker hidden for 14 frames while moving 3 px/frame reappears 18 px
    beyond where coasting stops: outside MATLAB's 2x window, inside robust
    mode's growing window."""
    n = 40
    path = np.column_stack([60 + 3.0 * np.arange(n), np.full(n, 100.0)])
    hidden = (np.arange(n) >= 10) & (np.arange(n) < 24)
    p = path.copy()
    p[hidden] = np.nan
    matlab, _ = _track_path(p, 20, TrackParams(searchHalfPx=8))
    robust, flags = _track_path(p, 20, TrackParams(searchHalfPx=8, robust=True))
    assert np.isnan(matlab[24:]).all()
    assert np.isfinite(robust[24:]).all() and flags[24] == 2
    assert np.max(np.linalg.norm(robust[24:] - path[24:], axis=1)) < 0.2


def test_robust_off_by_default_and_smooth_motion_identical():
    assert TrackParams().robust is False
    n = 30
    path = np.column_stack([70 + 0.37 * np.arange(n), 90 + 0.21 * np.arange(n)])
    a, _ = _track_path(path, 20, TrackParams(searchHalfPx=8))
    b, _ = _track_path(path, 20, TrackParams(searchHalfPx=8, robust=True))
    assert np.array_equal(a, b)                                # no abnormal steps: identical results
