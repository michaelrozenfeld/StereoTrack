"""Stereo and 2D calibration: calibrate a synthetic rig with a known answer,
save, reload, and reconstruct."""
import json

import cv2
import numpy as np
import pytest

import synth_stereo as S
from stereotrack.core.calibrate import BoardSpec, Detector, calibrate
from stereotrack.core.calibration import StereoCalibration
from stereotrack.core.project import Project
from stereotrack.core.scale import ScaleCalibration


@pytest.fixture(scope="module")
def rig():
    spec = BoardSpec(cols=9, rows=6, square=20.0)
    det = Detector(spec)
    d1, d2 = [], []
    for a, b, _, _ in S.views(14, 9, 6, 20.0, seed=1):
        d1.append(det.detect(a))
        d2.append(det.detect(b))
    cal, rep = calibrate(d1, d2, S.SIZE, "k1, k2 (MATLAB default)", spec)
    return cal, rep


def test_symmetric_board_rejected():
    with pytest.raises(ValueError, match="symmetric"):
        Detector(BoardSpec(cols=8, rows=6))


def test_stereo_calibration_recovers_the_rig(rig):
    cal, rep = rig
    assert rep.n_pairs >= 8 and rep.rms_stereo < 0.2
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(cal.R @ S.R.T)[0])) < 0.1
    assert np.linalg.norm(cal.t - S.T) < 1.0                       # mm, baseline ~121 mm
    for c, K, D in ((cal.cam1, S.K1, S.D1), (cal.cam2, S.K2, S.D2)):
        assert np.allclose(c.K[:2, :2], K[:2, :2], atol=2.0)
        assert np.allclose(c.K[:2, 2], K[:2, 2] + 1, atol=2.0)     # MATLAB pixels: top-left centre = (1, 1)
        assert np.all(c.tangential == 0)                           # MATLAB default model: no tangential terms
        # k1 and k2 trade off against each other; what matters is where the model puts each ray in the image
        xy = np.mgrid[-0.35:0.36:0.07, -0.28:0.29:0.07].reshape(2, -1).T
        true = cv2.projectPoints(np.column_stack([xy, np.ones(len(xy))]), np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2) + 1
        assert np.max(np.linalg.norm(c.normalized_to_pixel(*c._distort_normalized(xy[:, 0], xy[:, 1])) - true, axis=1)) < 1.0
    assert len(rep.pairs) == len(rep.per_view1) == rep.n_pairs


def test_calibration_save_load_and_project_round_trip(rig, tmp_path):
    cal, _ = rig
    f = tmp_path / "stereo.json"
    cal.save_json(str(f))
    back = StereoCalibration.load(str(f))
    for a, b in ((cal.cam1, back.cam1), (cal.cam2, back.cam2)):
        assert np.array_equal(a.K, b.K) and np.array_equal(a.radial, b.radial) and a.image_size == b.image_size
    assert np.array_equal(cal.R, back.R) and np.array_equal(cal.t, back.t)
    p = Project(path=str(tmp_path / "p.stproj"))
    p.calibration = back
    p.save()
    assert np.array_equal(Project.load(p.path).calibration.F, cal.F)
    # a 2D scale file is refused with a clear message
    s = ScaleCalibration(p1=[1, 1], p2=[101, 1], distance=10)
    s.save(str(tmp_path / "scale.json"))
    with pytest.raises(ValueError, match="Not a stereo calibration"):
        StereoCalibration.load(str(tmp_path / "scale.json"))
    assert json.load(open(f))["pixel_convention"].startswith("matlab")


def test_reconstruction_with_the_calibration(rig):
    """3D points seen by the true cameras come back to within 1 mm (0.25 %) when
    triangulated from undistorted pixels. Triangulating raw pixels, as mk04
    (and so StereoTrack's 3D export) does, ignores the lens distortion."""
    cal, _ = rig
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.uniform(-60, 60, 50), rng.uniform(-40, 40, 50), rng.uniform(380, 460, 50)])
    p1 = cv2.projectPoints(X, np.zeros(3), np.zeros(3), S.K1, S.D1)[0].reshape(-1, 2) + 1
    p2 = cv2.projectPoints(X, cv2.Rodrigues(S.R)[0], S.T, S.K2, S.D2)[0].reshape(-1, 2) + 1
    W, err = cal.triangulate(cal.undistort(p1, 1), cal.undistort(p2, 2))
    assert np.max(np.linalg.norm(W - X, axis=1)) < 1.0 and np.max(err) < 0.1
    Wraw, _ = cal.triangulate(p1, p2)
    shift = np.linalg.norm(Wraw - W, axis=1)        # what ignoring the distortion moves the points by
    assert 0.2 < np.max(shift) < 5.0
