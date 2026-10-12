"""Gap filling: MATLAB fillmissing(Z, 'spline', 'MaxGap', maxGap + 1,
'EndValues', 'none') applied per column, as TM_Step2_RunAll's fillGaps."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def fill_gaps(Z: np.ndarray, max_gap: int) -> np.ndarray:
    """Spline-fill interior gaps of at most max_gap frames; longer gaps and the
    ends stay NaN. The spline is the not-a-knot cubic through every valid
    sample of the column (MATLAB's spline). Columns with fewer than 4 valid
    samples are left unchanged."""
    Z = np.asarray(Z, float)
    Zf = Z.copy()
    one_d = Zf.ndim == 1
    if one_d:
        Zf = Zf[:, None]
        Z2 = Z[:, None]
    else:
        Z2 = Z
    n = Z2.shape[0]
    t = np.arange(n, dtype=float)
    for m in range(Z2.shape[1]):
        ok = np.isfinite(Z2[:, m])
        if ok.sum() < 4 or ok.all():
            continue
        fill = np.zeros(n, bool)
        idx = np.flatnonzero(ok)
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gap + 1:
                fill[a + 1:b] = True
        if fill.any():
            cs = CubicSpline(t[ok], Z2[ok, m], bc_type="not-a-knot")
            Zf[fill, m] = cs(t[fill])
    return Zf[:, 0] if one_d else Zf


def nan_runs(mask: np.ndarray) -> np.ndarray:
    """[first, last] (inclusive, 0-based) of each run of True values."""
    m = np.asarray(mask, bool).ravel()
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return np.column_stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1])
