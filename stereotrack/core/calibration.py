"""Stereo camera model: what the MATLAB code takes from a stereoParameters
object (undistortPoints, FundamentalMatrix, epipolarLine, triangulate,
world2img).

Conventions
-----------
* Pixels are MATLAB pixels: top-left pixel centre at (1, 1). OpenCV
  calibrations (top-left pixel centre at (0, 0)) are shifted on import.
* R, t map camera-1 coordinates to camera-2 coordinates for column vectors:
  X2 = R @ X1 + t. MATLAB stores the transpose (RotationOfCamera2, row
  vectors: X2 = X1 * R + t); the loader converts.
* Distortion: radial k1, k2 (k3), tangential p1, p2, the model shared by
  MATLAB and OpenCV.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CameraModel:
    K: np.ndarray                        # 3x3, upper triangular, MATLAB pixel convention
    radial: np.ndarray                   # k1, k2[, k3]
    tangential: np.ndarray               # p1, p2
    image_size: tuple[int, int] | None   # (rows, cols)
    mean_reprojection_error: float = math.nan

    @classmethod
    def from_dict(cls, d: dict) -> "CameraModel":
        rad = np.asarray(d.get("radial", [0, 0]), float).ravel()
        tan = np.asarray(d.get("tangential", [0, 0]), float).ravel()
        size = d.get("image_size")
        return cls(K=np.asarray(d["K"], float).reshape(3, 3), radial=rad,
                   tangential=tan if tan.size == 2 else np.zeros(2),
                   image_size=tuple(int(v) for v in size) if size else None,
                   mean_reprojection_error=float(d.get("mean_reprojection_error", math.nan) or math.nan))

    def to_dict(self) -> dict:
        return {"K": self.K.tolist(), "radial": self.radial.tolist(), "tangential": self.tangential.tolist(),
                "image_size": list(self.image_size) if self.image_size else None,
                "mean_reprojection_error": None if math.isnan(self.mean_reprojection_error) else self.mean_reprojection_error}

    # -- distortion ---------------------------------------------------------
    def _distort_normalized(self, x, y):
        k = np.zeros(3)
        k[:min(3, self.radial.size)] = self.radial[:3]
        p1, p2 = self.tangential
        r2 = x * x + y * y
        radial = 1 + k[0] * r2 + k[1] * r2 * r2 + k[2] * r2 ** 3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def pixel_to_normalized(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        fx, s, cx = self.K[0]
        fy, cy = self.K[1, 1], self.K[1, 2]
        y = (pts[:, 1] - cy) / fy
        x = (pts[:, 0] - cx - s * y) / fx
        return x, y

    def normalized_to_pixel(self, x, y):
        fx, s, cx = self.K[0]
        fy, cy = self.K[1, 1], self.K[1, 2]
        return np.column_stack([fx * x + s * y + cx, fy * y + cy])

    def distort_pixels(self, pts):
        """Ideal (undistorted) pixels -> raw pixels."""
        x, y = self.pixel_to_normalized(pts)
        xd, yd = self._distort_normalized(x, y)
        return self.normalized_to_pixel(xd, yd)

    def undistort_pixels(self, pts, iterations: int = 50):
        """Raw pixels -> ideal pixels (undistortPoints), by Gauss-Newton to
        convergence on the distortion model."""
        pts = np.atleast_2d(np.asarray(pts, float))
        out = np.full_like(pts, np.nan)
        ok = np.all(np.isfinite(pts), axis=1)
        if not ok.any():
            return out
        xd, yd = self.pixel_to_normalized(pts[ok])
        x, y = xd.copy(), yd.copy()
        k = np.zeros(3)
        k[:min(3, self.radial.size)] = self.radial[:3]
        p1, p2 = self.tangential
        for _ in range(iterations):
            r2 = x * x + y * y
            rad = 1 + k[0] * r2 + k[1] * r2 * r2 + k[2] * r2 ** 3
            drad = 2 * k[0] + 4 * k[1] * r2 + 6 * k[2] * r2 * r2   # d(rad)/d(r2) * 2
            fx_ = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) - xd
            fy_ = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y - yd
            j11 = rad + x * x * drad + 2 * p1 * y + 6 * p2 * x
            j12 = x * y * drad + 2 * p1 * x + 2 * p2 * y
            j21 = x * y * drad + 2 * p1 * x + 2 * p2 * y
            j22 = rad + y * y * drad + 6 * p1 * y + 2 * p2 * x
            det = j11 * j22 - j12 * j21
            dx = (j22 * fx_ - j12 * fy_) / det
            dy = (-j21 * fx_ + j11 * fy_) / det
            x -= dx
            y -= dy
            if np.max(np.abs(dx) + np.abs(dy)) < 1e-15:
                break
        out[ok] = self.normalized_to_pixel(x, y)
        return out


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def rotation_matrix(axis: str, deg: float) -> np.ndarray:
    """mk04's output rotation, applied to column vectors as Rot @ p."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    axis = (axis or "NONE").upper()
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if axis == "Z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.eye(3)


@dataclass
class OutputFrame:
    """mk04's reconstructed-output convention: Y -> -Y, then a rotation."""
    flip_y: bool = True
    rotation_axis: str = "X"
    rotation_deg: float = -90.0

    @property
    def matrix(self) -> np.ndarray:
        F = np.diag([1.0, -1.0 if self.flip_y else 1.0, 1.0])
        return rotation_matrix(self.rotation_axis, self.rotation_deg) @ F

    def from_camera(self, W: np.ndarray) -> np.ndarray:
        """Camera-1 coordinates (triangulate) -> output coordinates."""
        return np.asarray(W, float) @ self.matrix.T

    def to_camera(self, P: np.ndarray) -> np.ndarray:
        return np.asarray(P, float) @ np.linalg.inv(self.matrix).T

    def to_dict(self):
        return {"flip_y": self.flip_y, "rotation_axis": self.rotation_axis, "rotation_deg": self.rotation_deg}

    @classmethod
    def from_dict(cls, d: dict | None) -> "OutputFrame":
        d = d or {}
        return cls(flip_y=bool(d.get("flip_y", True)), rotation_axis=str(d.get("rotation_axis", "X")),
                   rotation_deg=float(d.get("rotation_deg", -90.0)))


TRIANGULATION_METHOD = "dlt"   # MATLAB triangulate (verified to 1e-12 px on reprojection)


@dataclass
class StereoCalibration:
    cam1: CameraModel
    cam2: CameraModel
    R: np.ndarray            # X2 = R @ X1 + t
    t: np.ndarray
    units: str = "mm"
    source: str = ""
    info: dict = field(default_factory=dict)

    # -- construction ---------------------------------------------------------
    @classmethod
    def from_matlab_dict(cls, d: dict) -> "StereoCalibration":
        Rm = np.asarray(d["R_matlab"], float).reshape(3, 3)
        return cls(cam1=CameraModel.from_dict(d["camera1"]), cam2=CameraModel.from_dict(d["camera2"]),
                   R=Rm.T, t=np.asarray(d["T_matlab"], float).ravel(), units=d.get("units", "mm"),
                   source=d.get("source", ""), info={"variable": d.get("variable", "")})

    @classmethod
    def load(cls, path: str) -> "StereoCalibration":
        low = path.lower()
        if low.endswith(".mat"):
            from .matlab_io import load_stereo_params_dict
            return cls.from_matlab_dict(load_stereo_params_dict(path))
        if low.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                cal = cls.from_dict(json.load(f))
            cal.source = path
            return cal
        if low.endswith((".yml", ".yaml", ".xml")):
            return cls.from_opencv_file(path)
        raise ValueError("Unsupported calibration file: " + path)

    @classmethod
    def from_opencv(cls, K1, d1, K2, d2, R, T, image_size=None, units="mm", source="",
                    image_size2=None) -> "StereoCalibration":
        """From OpenCV stereoCalibrate output (0-based pixel centres)."""
        def cam(K, d, image_size):
            K = np.asarray(K, float).copy()
            K[0, 2] += 1.0
            K[1, 2] += 1.0
            d = np.asarray(d, float).ravel()
            d = np.concatenate([d, np.zeros(max(0, 5 - d.size))])
            radial = np.array([d[0], d[1], d[4]]) if d[4] != 0 else np.array([d[0], d[1]])
            return CameraModel(K=K, radial=radial, tangential=np.array([d[2], d[3]]),
                               image_size=tuple(image_size) if image_size else None)
        return cls(cam1=cam(K1, d1, image_size), cam2=cam(K2, d2, image_size2 or image_size), R=np.asarray(R, float),
                   t=np.asarray(T, float).ravel(),
                   units=units, source=source)

    @classmethod
    def from_opencv_file(cls, path: str) -> "StereoCalibration":
        import cv2
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        try:
            get = lambda *names: next((fs.getNode(n).mat() for n in names if not fs.getNode(n).empty()), None)  # noqa: E731
            K1, D1 = get("K1", "M1", "cameraMatrix1"), get("D1", "distCoeffs1")
            K2, D2 = get("K2", "M2", "cameraMatrix2"), get("D2", "distCoeffs2")
            R, T = get("R"), get("T")
            if any(v is None for v in (K1, D1, K2, D2, R, T)):
                raise ValueError("Expected K1, D1, K2, D2, R, T in " + path)
            size = get("image_size", "imageSize")
            sz = None if size is None else (int(size.ravel()[1]), int(size.ravel()[0]))
            return cls.from_opencv(K1, D1, K2, D2, R, T, image_size=sz, source=path)
        finally:
            fs.release()

    def to_dict(self) -> dict:
        return {"format": "StereoTrack calibration", "version": 1, "pixel_convention": "matlab (top-left pixel centre = 1,1)",
                "camera1": self.cam1.to_dict(), "camera2": self.cam2.to_dict(), "R": self.R.tolist(),
                "t": self.t.tolist(), "units": self.units, "source": self.source, "info": self.info}

    @classmethod
    def from_dict(cls, d: dict) -> "StereoCalibration":
        if "camera1" not in d or "camera2" not in d:
            raise ValueError("Not a stereo calibration file" + (f" (this is a '{d['format']}' file)" if d.get("format") else "")
                             + ". Stereo calibrations describe two cameras; 2D scale calibrations are loaded with one camera.")
        return cls(cam1=CameraModel.from_dict(d["camera1"]), cam2=CameraModel.from_dict(d["camera2"]),
                   R=np.asarray(d["R"], float).reshape(3, 3), t=np.asarray(d["t"], float).ravel(),
                   units=d.get("units", "mm"), source=d.get("source", ""), info=d.get("info", {}) or {})

    def save_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    # -- properties -----------------------------------------------------------
    def camera(self, c: int) -> CameraModel:
        return self.cam1 if c == 1 else self.cam2

    @property
    def baseline(self) -> float:
        """Distance between the camera centres."""
        return float(np.linalg.norm(self.R.T @ self.t))

    @property
    def F(self) -> np.ndarray:
        """Fundamental matrix in MATLAB's convention: [p2 1] F [p1 1]' = 0 for
        undistorted pixels."""
        F = np.linalg.inv(self.cam2.K).T @ skew(self.t) @ self.R @ np.linalg.inv(self.cam1.K)
        return F / F[2, 2] if abs(F[2, 2]) > 1e-300 else F

    def projection_matrices(self):
        P1 = self.cam1.K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = self.cam2.K @ np.hstack([self.R, self.t[:, None]])
        return P1, P2

    # -- geometry ---------------------------------------------------------------
    def undistort(self, pts, c: int):
        return self.camera(c).undistort_pixels(pts)

    def epipolar_distance(self, p1, p2) -> np.ndarray:
        """Mean point-to-epipolar-line distance (px) over both images, on
        undistorted points (MATLAB epipolarDistance)."""
        u1 = self.undistort(p1, 1)
        u2 = self.undistort(p2, 2)
        F = self.F
        h1 = np.column_stack([u1, np.ones(len(u1))])
        h2 = np.column_stack([u2, np.ones(len(u2))])
        L2 = h1 @ F.T        # lines in image 2
        L1 = h2 @ F          # lines in image 1
        d2 = np.abs(np.sum(L2 * h2, axis=1)) / np.hypot(L2[:, 0], L2[:, 1])
        d1 = np.abs(np.sum(L1 * h1, axis=1)) / np.hypot(L1[:, 0], L1[:, 1])
        return (d1 + d2) / 2

    def epipolar_line(self, other_xy, other_cam: int) -> np.ndarray:
        """Line [a b c] (a x + b y + c = 0, undistorted pixels) in the image of
        the camera that is not other_cam, for a raw point seen by other_cam."""
        u = self.undistort(np.atleast_2d(other_xy), other_cam)[0]
        h = np.array([u[0], u[1], 1.0])
        return self.F @ h if other_cam == 1 else self.F.T @ h

    def epipolar_check(self, other_xy, other_cam: int, frame_size, xy=None):
        """MATLAB epipolarCheck (TM_Step1_Setup). Returns (d, xy_on, line_xy):
        d = two-image distance for xy, xy_on = xy moved perpendicular onto the
        line, line_xy = two points spanning the image (drawn without lens
        distortion). frame_size = (rows, cols)."""
        L = self.epipolar_line(other_xy, other_cam)
        n = L[:2] / np.linalg.norm(L[:2])
        c = np.array([frame_size[1], frame_size[0]], float) / 2
        foot = c - (L @ np.array([c[0], c[1], 1.0]) / np.linalg.norm(L[:2])) * n
        span = np.linalg.norm(frame_size)
        line_xy = foot + np.outer([-span, span], [-n[1], n[0]])
        if xy is None:
            return math.nan, None, line_xy
        xy = np.asarray(xy, float)
        this_cam = 3 - other_cam
        u = self.undistort(np.atleast_2d(xy), this_cam)[0]
        if other_cam == 1:
            d = float(self.epipolar_distance(np.atleast_2d(other_xy), np.atleast_2d(xy))[0])
        else:
            d = float(self.epipolar_distance(np.atleast_2d(xy), np.atleast_2d(other_xy))[0])
        xy_on = xy - (L @ np.array([u[0], u[1], 1.0]) / np.linalg.norm(L[:2])) * n
        return d, xy_on, line_xy

    def triangulate(self, p1, p2, method: str | None = None):
        """3-D points in camera-1 coordinates from pixel pairs, and the mean
        reprojection error of the two images, as MATLAB's triangulate: no lens
        distortion is applied (mk04 passes raw pixels, and so do callers here).
        """
        p1 = np.atleast_2d(np.asarray(p1, float))
        p2 = np.atleast_2d(np.asarray(p2, float))
        P1, P2 = self.projection_matrices()
        method = method or TRIANGULATION_METHOD
        if method == "midpoint":
            W = _triangulate_midpoint(p1, p2, P1, P2)
        else:
            W = _triangulate_dlt(p1, p2, P1, P2)
        e1 = np.hypot(*(project(W, P1) - p1).T)
        e2 = np.hypot(*(project(W, P2) - p2).T)
        return W, (e1 + e2) / 2

    def project(self, W, c: int, distort: bool = True) -> np.ndarray:
        """Camera-1 coordinates -> raw (distorted) pixels of camera c (world2img)."""
        P1, P2 = self.projection_matrices()
        px = project(np.atleast_2d(W), P1 if c == 1 else P2)
        return self.camera(c).distort_pixels(px) if distort else px

    def summary(self) -> dict:
        return {"units": self.units, "baseline": self.baseline,
                "fx1": self.cam1.K[0, 0], "fx2": self.cam2.K[0, 0],
                "image_size1": self.cam1.image_size, "image_size2": self.cam2.image_size,
                "reproj1": self.cam1.mean_reprojection_error, "reproj2": self.cam2.mean_reprojection_error}


def project(W: np.ndarray, P: np.ndarray) -> np.ndarray:
    h = np.column_stack([W, np.ones(len(W))]) @ P.T
    return h[:, :2] / h[:, 2:3]


def _triangulate_midpoint(p1, p2, P1, P2):
    """Midpoint of the shortest segment between the two lines of sight."""
    M1, M2 = P1[:, :3], P2[:, :3]
    c1 = -np.linalg.solve(M1, P1[:, 3])
    c2 = -np.linalg.solve(M2, P2[:, 3])
    a1 = np.linalg.solve(M1, np.column_stack([p1, np.ones(len(p1))]).T).T
    a2 = np.linalg.solve(M2, np.column_stack([p2, np.ones(len(p2))]).T).T
    y = c2 - c1
    out = np.empty((len(p1), 3))
    for i in range(len(p1)):
        A = np.column_stack([a1[i], -a2[i]])
        alpha = np.linalg.solve(A.T @ A, A.T @ y)
        out[i] = (c1 + alpha[0] * a1[i] + c2 + alpha[1] * a2[i]) / 2
    return out


def _triangulate_dlt(p1, p2, P1, P2):
    out = np.empty((len(p1), 3))
    for i in range(len(p1)):
        A = np.vstack([p1[i, 0] * P1[2] - P1[0], p1[i, 1] * P1[2] - P1[1],
                       p2[i, 0] * P2[2] - P2[0], p2[i, 1] * P2[2] - P2[1]])
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        out[i] = X[:3] / X[3]
    return out
