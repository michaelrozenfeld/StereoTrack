"""Synthetic stereo rig for calibration tests: renders a flat checkerboard seen
by two distorted pinhole cameras with a known calibration (OpenCV pixel
convention: top-left pixel centre = 0, 0)."""
from __future__ import annotations

import cv2
import numpy as np

SIZE = (480, 640)                                   # rows, cols
K1 = np.array([[800.0, 0, 322.0], [0, 805.0, 236.0], [0, 0, 1]])
K2 = np.array([[780.0, 0, 315.0], [0, 782.0, 245.0], [0, 0, 1]])
D1 = np.array([-0.12, 0.08, 0.0, 0.0, 0.0])        # k1 k2 p1 p2 k3 (MATLAB default model: radial only)
D2 = np.array([-0.10, 0.05, 0.0, 0.0, 0.0])
R = cv2.Rodrigues(np.array([0.02, -0.25, 0.01]))[0]   # X2 = R X1 + T
T = np.array([120.0, 2.0, 15.0])                      # mm


def board_pose(k: int, n: int, rng):
    """Board pose (rotation, translation) in camera-1 coordinates, varied over the views."""
    a = 2 * np.pi * k / n
    rvec = np.array([0.35 * np.sin(a), 0.35 * np.cos(1.3 * a), 0.15 * np.sin(2 * a)]) + rng.normal(0, 0.05, 3)
    t = np.array([-30 + 25 * np.cos(a), -20 + 15 * np.sin(a), 420 + 60 * np.sin(0.7 * a)])
    return cv2.Rodrigues(rvec)[0], t


def render(K, D, Rb, tb, cols, rows, square, size=SIZE, ss=2):
    """Image of a board with cols x rows inner corners (origin at inner corner 0,
    x along cols) placed at X_cam = Rb @ X_board + tb. Supersampled ss x ss."""
    h, w = size
    ys, xs = np.mgrid[0:h * ss, 0:w * ss].astype(np.float64)
    pix = np.column_stack([(xs.ravel() + 0.5) / ss - 0.5, (ys.ravel() + 0.5) / ss - 0.5])
    und = cv2.undistortPoints(pix.reshape(-1, 1, 2), K, D, None, None, None,
                                  (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-10)).reshape(-1, 2)
    rays = np.column_stack([und, np.ones(len(und))])
    n = Rb[:, 2]                                      # board normal in camera coordinates
    s = (n @ tb) / (rays @ n)
    P = rays * s[:, None] - tb                        # point on the board, camera axes
    bx, by = P @ Rb[:, 0], P @ Rb[:, 1]
    i, j = np.floor(bx / square) + 1, np.floor(by / square) + 1
    inside = (i >= 0) & (i <= cols) & (j >= 0) & (j <= rows) & (s > 0)
    white = ((i + j) % 2 == 1)
    img = np.where(inside, np.where(white, 230.0, 25.0), 140.0)
    img = img.reshape(h, ss, w, ss).mean(axis=(1, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def corners_gt(K, D, Rb, tb, cols, rows, square, Rc=np.eye(3), tc=np.zeros(3)):
    g = np.zeros((rows * cols, 3))
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    X = (Rb @ g.T).T + tb
    X = (Rc @ X.T).T + tc
    p, _ = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, D)
    return p.reshape(-1, 2)


def views(n=16, cols=9, rows=6, square=20.0, seed=0):
    """[(img1, img2, gt1, gt2)] for n board poses."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        Rb, tb = board_pose(k, n, rng)
        tb2 = R @ tb + T
        Rb2 = R @ Rb
        out.append((render(K1, D1, Rb, tb, cols, rows, square), render(K2, D2, Rb2, tb2, cols, rows, square),
                    corners_gt(K1, D1, Rb, tb, cols, rows, square), corners_gt(K2, D2, Rb2, tb2, cols, rows, square)))
    return out
