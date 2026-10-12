"""Stereo calibration from checkerboard or ChArUco images (OpenCV), producing
a StereoCalibration in the MATLAB pixel convention."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .calibration import StereoCalibration

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
DICTIONARIES = ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000", "DICT_5X5_50", "DICT_5X5_100",
                "DICT_5X5_250", "DICT_5X5_1000", "DICT_6X6_50", "DICT_6X6_250", "DICT_6X6_1000", "DICT_APRILTAG_36h11"]
MODELS = {
    "k1, k2 + tangential (MATLAB default)": cv2.CALIB_FIX_K3,
    "k1, k2, k3 + tangential": 0,
    "k1, k2 only": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
}


@dataclass
class BoardSpec:
    kind: str = "checkerboard"     # 'checkerboard' | 'charuco'
    cols: int = 9                  # checkerboard: inner corners across; ChArUco: squares across
    rows: int = 6
    square: float = 3.0
    marker: float = 2.0            # ChArUco only
    dictionary: str = "DICT_4X4_1000"
    units: str = "mm"
    legacy: bool = False           # ChArUco boards made with OpenCV < 4.6 (even row count)

    def _charuco(self):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        b = cv2.aruco.CharucoBoard((self.cols, self.rows), self.square, self.marker, d)
        if self.legacy:
            b.setLegacyPattern(True)
        return b


@dataclass
class Detection:
    ok: bool
    obj: np.ndarray | None = None      # (N, 3) float32
    img: np.ndarray | None = None      # (N, 2) float32, OpenCV pixels (top-left centre = 0, 0)
    ids: np.ndarray | None = None      # corner ids (ChArUco) or 0..N-1


class Detector:
    def __init__(self, spec: BoardSpec):
        self.spec = spec
        if spec.kind == "charuco":
            self.board = spec._charuco()
            self.det = cv2.aruco.CharucoDetector(self.board)
        else:
            g = np.zeros((spec.rows * spec.cols, 3), np.float32)
            g[:, :2] = np.mgrid[0:spec.cols, 0:spec.rows].T.reshape(-1, 2) * spec.square
            self.grid = g

    def detect(self, gray: np.ndarray) -> Detection:
        s = self.spec
        if s.kind == "charuco":
            cc, ci, _, _ = self.det.detectBoard(gray)
            if cc is None or ci is None or len(cc) < 6:
                return Detection(False)
            obj, img = self.board.matchImagePoints(cc, ci)
            return Detection(True, obj.reshape(-1, 3).astype(np.float32), img.reshape(-1, 2).astype(np.float32),
                             np.asarray(ci).ravel())
        ok, corners = cv2.findChessboardCornersSB(gray, (s.cols, s.rows), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not ok:
            ok, corners = cv2.findChessboardCorners(gray, (s.cols, s.rows),
                                                    flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                return Detection(False)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
        return Detection(True, self.grid.copy(), corners.reshape(-1, 2).astype(np.float32), np.arange(len(self.grid)))


def list_sources(path: str, every: int = 10) -> list[tuple[str, object]]:
    """[(label, key)] for a folder of images (sorted by name) or a video (every Nth frame)."""
    if os.path.isdir(path):
        files = sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith(IMAGE_EXT))
        return [(os.path.basename(f), f) for f in files]
    from .video import count_frames
    n = count_frames(path)
    return [(f"frame {k}", k) for k in range(0, n, max(1, every))]


def load_gray(path: str, key) -> np.ndarray | None:
    if isinstance(key, str):
        img = cv2.imread(key, cv2.IMREAD_GRAYSCALE)
        return img
    from .video import FrameSource
    src = _sources.get(path)
    if src is None:
        src = _sources[path] = FrameSource(path)
    fr = src.get(int(key))
    return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr is not None else None


_sources: dict = {}   # one exact frame reader per calibration video


@dataclass
class CalibrationReport:
    rms1: float
    rms2: float
    rms_stereo: float
    mean_err1: float
    mean_err2: float
    n1: int
    n2: int
    n_pairs: int
    per_view1: list = field(default_factory=list)
    per_view2: list = field(default_factory=list)
    baseline: float = 0.0

    def text(self, units="mm") -> str:
        return (f"Camera 1: {self.n1} views, RMS {self.rms1:.3f} px, mean error {self.mean_err1:.3f} px\n"
                f"Camera 2: {self.n2} views, RMS {self.rms2:.3f} px, mean error {self.mean_err2:.3f} px\n"
                f"Stereo:   {self.n_pairs} pairs, RMS {self.rms_stereo:.3f} px\n"
                f"Baseline: {self.baseline:.3f} {units}")


def _mean_errors(obj, img, K, D, rvecs, tvecs):
    errs = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, r, t, K, D)
        errs.append(float(np.mean(np.linalg.norm(p.reshape(-1, 2) - i.reshape(-1, 2), axis=1))))
    return errs


def calibrate(det1: list[Detection], det2: list[Detection], image_size: tuple[int, int], model: str, spec: BoardSpec,
              source: str = "") -> tuple[StereoCalibration, CalibrationReport]:
    """det1[k], det2[k] are the detections of the k-th synchronized pair.
    image_size = (rows, cols)."""
    flags = MODELS.get(model, cv2.CALIB_FIX_K3)
    size_wh = (int(image_size[1]), int(image_size[0]))

    def intrinsics(dets):
        obj = [d.obj for d in dets if d.ok]
        img = [d.img for d in dets if d.ok]
        if len(obj) < 3:
            raise ValueError("Each camera needs at least 3 views with a detected board.")
        rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, size_wh, None, None, flags=flags)
        return rms, K, D, _mean_errors(obj, img, K, D, rv, tv), len(obj)

    rms1, K1, D1, pv1, n1 = intrinsics(det1)
    rms2, K2, D2, pv2, n2 = intrinsics(det2)
    obj, i1, i2 = [], [], []
    for a, b in zip(det1, det2):
        if not (a.ok and b.ok):
            continue
        common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
        if len(common) < 6:
            continue
        obj.append(a.obj[ia])
        i1.append(a.img[ia])
        i2.append(b.img[ib])
    if len(obj) < 3:
        raise ValueError("At least 3 image pairs need the board detected in both cameras.")
    rms_s, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj, i1, i2, K1, D1, K2, D2, size_wh, flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9))
    cal = StereoCalibration.from_opencv(K1, D1, K2, D2, R, T, image_size=image_size, units=spec.units, source=source)
    cal.cam1.mean_reprojection_error = float(np.mean(pv1))
    cal.cam2.mean_reprojection_error = float(np.mean(pv2))
    rep = CalibrationReport(rms1=rms1, rms2=rms2, rms_stereo=rms_s, mean_err1=float(np.mean(pv1)), mean_err2=float(np.mean(pv2)),
                            n1=n1, n2=n2, n_pairs=len(obj), per_view1=pv1, per_view2=pv2, baseline=cal.baseline)
    cal.info = {"board": spec.__dict__, "model": model, "report": rep.text(spec.units), "made_with": "StereoTrack calibration wizard"}
    return cal, rep
