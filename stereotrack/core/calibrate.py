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
MODELS = {   # MATLAB's options: 2 or 3 radial coefficients, tangential on or off (default 2, off); no skew
    "k1, k2 (MATLAB default)": cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
    "k1, k2 + tangential": cv2.CALIB_FIX_K3,
    "k1, k2, k3": cv2.CALIB_ZERO_TANGENT_DIST,
    "k1, k2, k3 + tangential": 0,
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
            if spec.cols % 2 == spec.rows % 2:
                # A symmetric board looks the same turned 180°: the two cameras can number its corners in
                # opposite directions, which silently ruins the stereo calibration. MATLAB refuses these too.
                raise ValueError(f"A {spec.cols} x {spec.rows} inner-corner checkerboard is symmetric (turned 180° it looks "
                                 "the same), so the cameras cannot agree on which corner is which. Use a board with an "
                                 "even number of inner corners along one side and an odd number along the other "
                                 "(for example 9 x 6), as MATLAB requires.")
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
        img = dark_corner_first(gray, corners.reshape(-1, 2).astype(np.float32), s.cols, s.rows)
        return Detection(True, self.grid.copy(), img, np.arange(len(self.grid)))


def dark_corner_first(gray: np.ndarray, img: np.ndarray, cols: int, rows: int) -> np.ndarray:
    """Corners numbered from the end whose outer corner square is dark. On a
    board with an odd and an even square count the two ends' corner squares
    differ in colour, so this numbers the corners the same way in every image
    and camera whichever detector found them (the only other possible
    numbering is the reverse, a 180° turn)."""
    def outer(i, j):    # grey level in the corner square beyond corner i, diagonally away from corner j
        p = img[i] + 0.5 * (img[i] - img[j])
        x, y = int(round(float(p[0]))), int(round(float(p[1])))
        if not (2 <= x < gray.shape[1] - 2 and 2 <= y < gray.shape[0] - 2):
            return None
        return float(gray[y - 2:y + 3, x - 2:x + 3].mean())
    a, b = outer(0, cols + 1), outer(len(img) - 1, len(img) - cols - 2)
    if a is not None and b is not None and a > b:
        return img[::-1].copy()
    return img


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
    per_view1: list = field(default_factory=list)   # mean error per pair used (final stereo model), Camera 1
    per_view2: list = field(default_factory=list)
    baseline: float = 0.0
    pairs: list = field(default_factory=list)       # index (into the detections) of each pair used

    def text(self, units="mm") -> str:
        return (f"Camera 1 alone: {self.n1} views, RMS {self.rms1:.3f} px\n"
                f"Camera 2 alone: {self.n2} views, RMS {self.rms2:.3f} px\n"
                f"Stereo (both refined together): {self.n_pairs} pairs, RMS {self.rms_stereo:.3f} px, "
                f"mean error Camera 1 {self.mean_err1:.3f} px, Camera 2 {self.mean_err2:.3f} px\n"
                f"Baseline: {self.baseline:.3f} {units}")


def _mean_errors(obj, img, K, D, rvecs, tvecs):
    errs = []
    for o, i, r, t in zip(obj, img, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, r, t, K, D)
        errs.append(float(np.mean(np.linalg.norm(p.reshape(-1, 2) - i.reshape(-1, 2), axis=1))))
    return errs


def calibrate(det1: list[Detection], det2: list[Detection], image_size: tuple[int, int], model: str, spec: BoardSpec,
              source: str = "", image_size2: tuple[int, int] | None = None) -> tuple[StereoCalibration, CalibrationReport]:
    """det1[k], det2[k] are the detections of the k-th synchronized pair.
    image_size = (rows, cols) of Camera 1 (image_size2: Camera 2's, if different).

    As MATLAB's Stereo Camera Calibrator: each camera is first calibrated
    alone (the initial guess), then both cameras' intrinsics, distortion and
    the pose between them are refined together over the pairs, so the stereo
    geometry can correct the intrinsics. Errors are those of the final model."""
    flags = MODELS.get(model, MODELS["k1, k2 (MATLAB default)"])
    sizes = [(int(s[1]), int(s[0])) for s in (image_size, image_size2 or image_size)]

    def intrinsics(dets, size_wh):
        obj = [d.obj for d in dets if d.ok]
        img = [d.img for d in dets if d.ok]
        if len(obj) < 3:
            raise ValueError("Each camera needs at least 3 views with a detected board.")
        rms, K, D, _, _ = cv2.calibrateCamera(obj, img, size_wh, None, None, flags=flags)
        return rms, K, D, len(obj)

    rms1, K1, D1, n1 = intrinsics(det1, sizes[0])
    rms2, K2, D2, n2 = intrinsics(det2, sizes[1])
    obj, i1, i2, used = [], [], [], []
    for k, (a, b) in enumerate(zip(det1, det2)):
        if not (a.ok and b.ok):
            continue
        common, ia, ib = np.intersect1d(a.ids, b.ids, return_indices=True)
        if len(common) < 6:
            continue
        obj.append(a.obj[ia])
        i1.append(a.img[ia])
        i2.append(b.img[ib])
        used.append(k)
    if len(obj) < 3:
        raise ValueError("At least 3 image pairs need the board detected in both cameras.")
    rms_s, K1, D1, K2, D2, R, T, _, _, rv, tv, _ = cv2.stereoCalibrateExtended(
        obj, i1, i2, K1, D1, K2, D2, sizes[0], None, None, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9))
    rv2 = [cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0] for r in rv]
    tv2 = [R @ np.asarray(t).reshape(3, 1) + np.asarray(T).reshape(3, 1) for t in tv]
    pv1 = _mean_errors(obj, i1, K1, D1, rv, tv)
    pv2 = _mean_errors(obj, i2, K2, D2, rv2, tv2)
    cal = StereoCalibration.from_opencv(K1, D1, K2, D2, R, T, image_size=image_size, units=spec.units, source=source,
                                        image_size2=image_size2)
    cal.cam1.mean_reprojection_error = float(np.mean(pv1))
    cal.cam2.mean_reprojection_error = float(np.mean(pv2))
    rep = CalibrationReport(rms1=rms1, rms2=rms2, rms_stereo=rms_s, mean_err1=float(np.mean(pv1)), mean_err2=float(np.mean(pv2)),
                            n1=n1, n2=n2, n_pairs=len(obj), per_view1=pv1, per_view2=pv2, baseline=cal.baseline,
                            pairs=used)
    cal.info = {"board": spec.__dict__, "model": model, "report": rep.text(spec.units), "made_with": "StereoTrack calibration wizard"}
    return cal, rep
