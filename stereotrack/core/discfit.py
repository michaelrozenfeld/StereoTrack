"""Snap a click to the centre of a dark round marker (MATLAB fitDisc)."""
from __future__ import annotations

import math

import numpy as np

from .imgproc import mround_int, regional_max
from .ncc import match_template, subpixel_offset

DISC_MIN_NCC = 0.6   # below this there is no dark circular marker near the click


def disc_template(d: int) -> tuple[np.ndarray, int]:
    """Dark antialiased disc of diameter d on a light background (0 inside,
    1 outside, 1-px ramp). The background ring is thin (15 % of d) so a
    neighbouring marker barely enters it. Returns (template, half-size)."""
    h = int(math.ceil(d / 2)) + max(2, mround_int(0.15 * d))
    x, y = np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1))
    tpl = np.clip(np.hypot(x, y) - d / 2 + 0.5, 0, 1).astype(np.float32)
    return tpl, h


def fit_disc(frame: np.ndarray, click, D: float, snap_radius: float | None = None,
             invert: bool = False):
    """Best-fitting disc of diameter 0.8-1.2 D within D/4 (at least 3 px) of the
    click, so the tracked point is the marker centre rather than wherever the
    user clicked. A neighbour can make the correlation rise toward the window
    border above the marker's own peak, so the best interior local maximum is
    taken, not the global one.

    Returns (xy, diameter, score). score < DISC_MIN_NCC means no marker.
    invert=True fits a light disc on a dark background (an extension; the
    MATLAB code fits dark markers only).
    """
    click = np.asarray(click, dtype=float)
    xy, diam, score = click.copy(), D, -1.0
    R = snap_radius if snap_radius is not None else max(3.0, D / 4)
    for d in range(max(3, mround_int(0.8 * D)), mround_int(1.2 * D) + 1):
        tpl, h = disc_template(d)
        if invert:
            tpl = 1 - tpl
        m = match_template(frame, tpl, np.array([h, h], float), click, R, None, 0, "Gaussian",
                           with_margin=False)
        if m.V is None:
            continue
        V = m.V
        is_max = regional_max(V)
        is_max[[0, -1], :] = False
        is_max[:, [0, -1]] = False
        if not is_max.any():
            continue
        # first maximum in MATLAB's column-major find order
        rr, cc = np.nonzero(is_max.T)
        cand_c, cand_r = rr, cc
        vals = V[cand_r, cand_c]
        j = int(np.argmax(vals))
        pk = float(vals[j])
        if pk <= score:
            continue
        r, c = int(cand_r[j]), int(cand_c[j])
        xy = m.p0 + np.array([c, r]) + np.array([
            subpixel_offset(V[r, c - 1], pk, V[r, c + 1], "Gaussian"),
            subpixel_offset(V[r - 1, c], pk, V[r + 1, c], "Gaussian")])
        diam = d
        score = pk
    return xy, float(diam), float(score)
