"""Image helpers that reproduce the MATLAB functions the tracker relies on.

Pixel convention (as MATLAB and its calibration): a position [x y] is
[column row] with the centre of the top-left pixel at (1, 1). Arrays are
indexed [row - 1, col - 1] only here, at the image boundary.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

# rgb2gray coefficients: first row of inv([1 .956 .621; 1 -.272 -.647; 1 -1.106 1.703]).
_RGB2GRAY = (0.298936021293775, 0.587043074451121, 0.114020904255103)


def mround(x):
    """MATLAB round: halves away from zero (numpy rounds halves to even)."""
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def mround_int(x: float) -> int:
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def gray_patch(frame: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """im2single(im2gray(frame(r0:r1, c0:c1, :))) with 1-based inclusive bounds.

    frame is a BGR uint8 image (OpenCV order) or a 2-D grey image. Only the
    pixels needed are converted, never the whole frame. MATLAB's rgb2gray on
    uint8 rounds to uint8 before im2single, so the same is done here.
    """
    p = frame[r0 - 1:r1, c0 - 1:c1]
    if p.ndim == 2:
        g = p.astype(np.float32)
    else:
        b = p[..., 0].astype(np.float32)
        gr = p[..., 1].astype(np.float32)
        r = p[..., 2].astype(np.float32)
        g = np.floor(_RGB2GRAY[0] * r + _RGB2GRAY[1] * gr + _RGB2GRAY[2] * b + 0.5)
    if frame.dtype == np.uint16:
        return g / np.float32(65535.0)
    if frame.dtype in (np.float32, np.float64):
        return g
    return g / np.float32(255.0)


def to_gray_u8(frame: np.ndarray) -> np.ndarray:
    """Whole-frame grey image (uint8) with MATLAB's coefficients, for display and detection."""
    if frame.ndim == 2:
        return frame
    f = frame.astype(np.float32)
    g = _RGB2GRAY[0] * f[..., 2] + _RGB2GRAY[1] * f[..., 1] + _RGB2GRAY[2] * f[..., 0]
    return np.clip(np.floor(g + 0.5), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# imresize (bicubic, antialiasing when shrinking), as MATLAB's imresize.m
# ---------------------------------------------------------------------------

def _cubic(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    ax2 = ax * ax
    ax3 = ax2 * ax
    return ((1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def _contributions(in_len: int, out_len: int, scale: float):
    kernel_width = 4.0
    if scale < 1:
        h = lambda x: scale * _cubic(scale * x)  # noqa: E731
        kernel_width = kernel_width / scale
    else:
        h = _cubic
    x = np.arange(1, out_len + 1, dtype=float)
    u = x / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - kernel_width / 2)
    P = int(math.ceil(kernel_width)) + 2
    ind = left[:, None] + np.arange(P)[None, :]
    w = h(u[:, None] - ind)
    w = w / w.sum(axis=1, keepdims=True)
    aux = np.concatenate([np.arange(1, in_len + 1), np.arange(in_len, 0, -1)])
    ind = aux[np.mod(ind.astype(np.int64) - 1, aux.size)]
    keep = np.any(w != 0, axis=0)
    return w[:, keep], ind[:, keep] - 1   # 0-based indices


def imresize(img: np.ndarray, scale: float) -> np.ndarray:
    """MATLAB imresize(img, scale) for a 2-D float image (bicubic, antialiased)."""
    if scale == 1:
        return img
    out_rows = int(math.ceil(scale * img.shape[0]))   # same float arithmetic as MATLAB
    out_cols = int(math.ceil(scale * img.shape[1]))
    a = img.astype(np.float64)
    # MATLAB resizes the dimension with the smaller scale first; equal scales: rows first.
    w, ind = _contributions(img.shape[0], out_rows, scale)
    a = np.einsum('ok,okc->oc', w, a[ind, :])
    w, ind = _contributions(img.shape[1], out_cols, scale)
    a = np.einsum('ok,rok->ro', w, a[:, ind])
    return a.astype(img.dtype, copy=False)


# ---------------------------------------------------------------------------
# imregionalmax (8-connected), exact including plateaus
# ---------------------------------------------------------------------------

_SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def regional_max(V: np.ndarray) -> np.ndarray:
    """Logical mask of 8-connected regional maxima, as MATLAB imregionalmax.

    A regional maximum is a connected plateau of equal value whose neighbours
    are all strictly lower. Pixels outside the image are not neighbours.
    """
    V = np.asarray(V, dtype=np.float64)
    if V.size == 0:
        return np.zeros(V.shape, bool)
    mx = ndimage.maximum_filter(V, size=3, mode='constant', cval=-np.inf)
    cand = (V >= mx) & ~np.isnan(V)
    if not cand.any():
        return cand
    # Plateau handling: a candidate component that touches an equal-valued
    # non-candidate pixel belongs to a plateau that has a higher neighbour.
    lab, n = ndimage.label(cand, structure=np.ones((3, 3), int))
    if n == 0:
        return cand
    bad = np.zeros(n + 1, bool)
    H, W = V.shape
    for dr, dc in _SHIFTS:
        rs = slice(max(0, -dr), H - max(0, dr))
        cs = slice(max(0, -dc), W - max(0, dc))
        rt = slice(max(0, dr), H - max(0, -dr))
        ct = slice(max(0, dc), W - max(0, -dc))
        a_c = cand[rs, cs]
        b_nc = ~cand[rt, ct]
        eq = V[rs, cs] == V[rt, ct]
        hit = a_c & b_nc & eq
        if hit.any():
            bad[np.unique(lab[rs, cs][hit])] = True
    bad[0] = False
    if bad.any():
        cand &= ~bad[lab]
    return cand
