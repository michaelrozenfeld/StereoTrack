"""Normalized cross-correlation matching, translated from the MATLAB tracker.

cv2.matchTemplate with TM_CCOEFF_NORMED computes exactly normxcorr2 over the
positions where the template lies fully inside the image (the 'valid' part
the MATLAB code keeps), including 0 for windows without contrast.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .imgproc import gray_patch, imresize, mround_int, regional_max


@dataclass
class Match:
    xy: np.ndarray = field(default_factory=lambda: np.array([np.nan, np.nan]))
    peak: float = math.nan
    margin: float = math.nan
    edge: bool = False
    V: np.ndarray | None = None          # correlation surface (rows = y)
    p0: np.ndarray = field(default_factory=lambda: np.array([np.nan, np.nan]))  # point position of V[0, 0]
    box: np.ndarray = field(default_factory=lambda: np.full(4, np.nan))         # [x y w h], outer pixel edges
    scale: float = math.nan
    src: int = 0
    code: int = 7
    orig_peak: float = math.nan          # tracker: the original template's NCC for this point
    orig_xy: np.ndarray | None = None    # tracker: where the original template matched best
    angle: float = 0.0                   # tracker: rotation of the original template (degrees)
    orig_angle: float = math.nan         # tracker: best rotation of the original template


def subpixel_offset(a: float, b: float, c: float, method: str) -> float:
    """Vertex of the 3-point fit through (-1,a), (0,b), (1,c), clamped to +/-0.5.

    Gaussian = parabola through the logs (needs positive values, otherwise the
    parabola is used). A flat or upward fit gives no refinement.
    """
    if method == 'Gaussian' and a > 0 and b > 0 and c > 0:
        a, b, c = math.log(a), math.log(b), math.log(c)
    den = a - 2 * b + c
    d = (a - c) / (2 * den) if den < 0 else 0.0
    return max(min(d, 0.5), -0.5)


def cut_template(frame: np.ndarray, p, S: int):
    """S x S template (S odd) centred on the pixel nearest p.

    Returns (tpl, anchor) or (None, None) if the template would leave the frame
    or has no contrast. anchor is p relative to the template's top-left pixel:
    a match with the top-left at q puts the tracked point at q + anchor.
    """
    h = (S - 1) // 2
    q = np.array([mround_int(p[0]) - h, mround_int(p[1]) - h])
    H, W = frame.shape[:2]
    if q[0] < 1 or q[1] < 1 or q[0] + S - 1 > W or q[1] + S - 1 > H:
        return None, None
    G = gray_patch(frame, q[1], q[1] + S - 1, q[0], q[0] + S - 1)
    if float(np.std(G)) == 0.0:
        return None, None
    return G, np.asarray(p, dtype=float) - q


def crop_to_frame(tpl: np.ndarray, anchor, pred, R: float, frame_shape, keep: float):
    """Template cropped so it fits inside the frame for every position within
    R of pred, keeping at least keep px around the anchor. Near the border
    the full (padded) template does not fit although the marker is visible;
    the visible part is matched instead. Returns (tpl, anchor) unchanged when
    nothing needs cropping."""
    Sh, Sw = tpl.shape[:2]
    H, W = frame_shape[:2]
    a = np.asarray(anchor, dtype=float)
    pred = np.asarray(pred, dtype=float)
    lo = np.floor(pred - R - a) - 1                       # template top-left of the farthest candidates
    hi = np.ceil(pred + R - a) + 1
    cut_lo = np.maximum(0, 1 - lo)                        # columns / rows that would lie before pixel 1
    cut_hi = np.maximum(0, hi + np.array([Sw, Sh]) - 1 - np.array([W, H]))
    if not (cut_lo.any() or cut_hi.any()):
        return tpl, anchor
    core_lo = np.floor(a - keep)                          # keep the marker itself (0-based template index)
    core_hi = np.ceil(a + keep)
    cut_lo = np.minimum(cut_lo, np.maximum(core_lo, 0)).astype(int)
    cut_hi = np.minimum(cut_hi, np.maximum(np.array([Sw, Sh]) - 1 - core_hi, 0)).astype(int)
    t = tpl[cut_lo[1]:Sh - cut_hi[1], cut_lo[0]:Sw - cut_hi[0]]
    if min(t.shape[:2]) < 5 or float(np.std(t)) == 0.0:
        return tpl, anchor
    return t, a - cut_lo


def scale_template(tpl: np.ndarray, anchor: np.ndarray, s: float):
    """Template resized by s. imresize keeps the outer pixel edges aligned, so a
    point at pixel coordinate x (1-based) moves to s*(x - 0.5) + 0.5."""
    if s == 1:
        return tpl, anchor
    return imresize(tpl, s), s * (anchor + 0.5) - 0.5


def rotate_template(tpl: np.ndarray, anchor, deg: float) -> np.ndarray:
    """Template turned by deg (counter-clockwise on screen) about the anchor.
    Pixels from beyond the template's edge (its corners) are invalid: use it
    with a circular mask (match_template radius)."""
    if deg == 0:
        return tpl
    a = np.asarray(anchor, dtype=float)
    M = cv2.getRotationMatrix2D((float(a[0]), float(a[1])), float(deg), 1.0)
    return cv2.warpAffine(tpl, M, (tpl.shape[1], tpl.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def circle_mask(shape, anchor, radius: float) -> np.ndarray:
    """1 inside the circle of the given radius about the anchor (clipped to
    the template so no pixel from beyond its edge is used), else 0."""
    h, w = shape[:2]
    a = np.asarray(anchor, dtype=float)
    r = min(radius, a[0] + 0.5, a[1] + 0.5, w - 0.5 - a[0], h - 0.5 - a[1])
    ys, xs = np.mgrid[0:h, 0:w]
    return (np.hypot(xs - a[0], ys - a[1]) <= r).astype(np.float32)


def _argmax_colmajor(A: np.ndarray) -> tuple[int, int]:
    """(row, col) of the first maximum in MATLAB's column-major order."""
    k = int(np.argmax(A.ravel(order='F')))
    return k % A.shape[0], k // A.shape[0]


def match_template(frame: np.ndarray, tpl: np.ndarray, anchor, pred, R: float,
                   avoid_xy: np.ndarray | None, r0: float, method: str,
                   with_margin: bool = True, radius: float | None = None) -> Match:
    """NCC of tpl over every position that puts the tracked point within R px
    of pred, plus a one-pixel ring that detects a best match beyond the range.

    V[r, c] is the NCC with the tracked point at p0 + [c r]. Peaks within r0
    of avoid_xy (points already placed this frame) are not candidates. margin
    is the peak minus the best other local maximum more than r0 away (minus 0
    if there is none). radius: compare only the template pixels within this
    distance of the anchor (a circular template; None = the whole square).
    """
    Sh, Sw = tpl.shape[:2]          # square except for templates cropped at the image border
    anchor = np.asarray(anchor, dtype=float)
    pred = np.asarray(pred, dtype=float)
    H, W = frame.shape[:2]
    lo = np.maximum(np.floor(pred - R - anchor) - 1, 1).astype(int)
    hi = np.minimum(np.ceil(pred + R - anchor) + 1, np.array([W - Sw + 1, H - Sh + 1])).astype(int)
    m = Match(p0=lo + anchor)
    if np.any(hi - lo < 2):
        return m                     # no interior left inside the frame
    patch = gray_patch(frame, lo[1], hi[1] + Sh - 1, lo[0], hi[0] + Sw - 1)
    if radius is None:
        V = cv2.matchTemplate(patch, tpl.astype(np.float32, copy=False), cv2.TM_CCOEFF_NORMED).astype(np.float64)
    else:
        V = cv2.matchTemplate(patch, tpl.astype(np.float32, copy=False), cv2.TM_CCOEFF_NORMED,
                              mask=circle_mask(tpl.shape, anchor, radius)).astype(np.float64)
        V = np.clip(np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)   # no contrast: 0, as unmasked
    m.V = V
    nr, nc = V.shape
    xs = m.p0[0] + np.arange(nc)
    ys = m.p0[1] + np.arange(nr)
    Vs = V
    if avoid_xy is not None and len(avoid_xy):
        Vs = V.copy()
        for a in np.atleast_2d(avoid_xy):
            Vs[np.hypot(xs[None, :] - a[0], ys[:, None] - a[1]) < r0] = -np.inf
    r, c = _argmax_colmajor(Vs)
    peak = Vs[r, c]
    if not np.isfinite(peak):
        return m
    m.peak = float(peak)
    m.edge = r == 0 or c == 0 or r == nr - 1 or c == nc - 1
    if m.edge:
        m.xy = np.array([xs[c], ys[r]])   # not a local maximum inside the search range
    else:
        m.xy = np.array([xs[c] + subpixel_offset(V[r, c - 1], V[r, c], V[r, c + 1], method),
                         ys[r] + subpixel_offset(V[r - 1, c], V[r, c], V[r + 1, c], method)])
    m.box = np.array([m.xy[0] - anchor[0] - 0.5, m.xy[1] - anchor[1] - 0.5, Sw, Sh], dtype=float)
    if with_margin:
        # Border pixels of V are excluded: a slope running off the window
        # edge would count as a maximum there.
        is_max = regional_max(Vs) & np.isfinite(Vs)
        is_max &= np.hypot(xs[None, :] - xs[c], ys[:, None] - ys[r]) >= r0
        is_max[[0, -1], :] = False
        is_max[:, [0, -1]] = False
        others = Vs[is_max]
        best_other = max(float(others.max()), 0.0) if others.size else 0.0
        m.margin = float(peak) - best_other
    return m
