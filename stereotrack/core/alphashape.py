"""3-D alpha shape volume, as MATLAB alphaShape(P, alpha) / volume(shp).

The alpha shape is the set of Delaunay tetrahedra whose circumsphere radius
is at most alpha (MATLAB's HoleThreshold and RegionThreshold are 0, so
nothing is filled in or removed afterwards). Without alpha, MATLAB uses the
critical alpha that just encloses every point ('all-points').
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, QhullError


def _circumradii(P: np.ndarray, tets: np.ndarray) -> np.ndarray:
    a = P[tets[:, 0]]
    B = P[tets[:, 1:]] - a[:, None, :]              # (T, 3, 3) rows = b-a, c-a, d-a
    rhs = 0.5 * np.sum(B * B, axis=2)               # |v|^2 / 2
    with np.errstate(all="ignore"):
        x = np.linalg.solve(B, rhs[..., None])[..., 0]
    r = np.linalg.norm(x, axis=1)
    det = np.linalg.det(B)
    r[~np.isfinite(r) | (np.abs(det) < 1e-12 * np.max(np.abs(B), axis=(1, 2)) ** 3)] = np.inf
    return r


def _volumes(P, tets):
    a = P[tets[:, 0]]
    B = P[tets[:, 1:]] - a[:, None, :]
    return np.abs(np.linalg.det(B)) / 6.0


class AlphaShape3D:
    def __init__(self, points: np.ndarray, alpha: float | None = None):
        P = np.asarray(points, float)
        P = P[np.all(np.isfinite(P), axis=1)]
        self.points = P
        self.tets = np.zeros((0, 4), int)
        self.radii = np.zeros(0)
        if len(P) >= 4:
            try:
                tri = Delaunay(P, qhull_options="Qbb Qc Qz Q12 Qt")
                self.tets = tri.simplices
                self.radii = _circumradii(P, self.tets)
            except QhullError:
                pass   # all points coplanar or collinear: no volume
        self.vol_per_tet = _volumes(P, self.tets) if len(self.tets) else np.zeros(0)
        self.alpha = self.critical_alpha() if alpha is None else float(alpha)

    def critical_alpha(self) -> float:
        """Smallest alpha for which every point belongs to a tetrahedron."""
        if not len(self.tets):
            return float("nan")
        best = np.full(len(self.points), np.inf)
        for j in range(4):
            np.minimum.at(best, self.tets[:, j], self.radii)
        used = np.isfinite(best)
        return float(best[used].max()) if used.any() else float("nan")

    @property
    def inside(self) -> np.ndarray:
        return self.radii <= self.alpha

    def volume(self) -> float:
        if not len(self.tets) or not np.isfinite(self.alpha):
            return 0.0
        return float(self.vol_per_tet[self.inside].sum())

    def boundary_faces(self) -> np.ndarray:
        """Triangles on the surface of the shape (for plotting), outward order not guaranteed."""
        T = self.tets[self.inside]
        if not len(T):
            return np.zeros((0, 3), int)
        faces = np.vstack([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]])
        key = np.sort(faces, axis=1)
        _, idx, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
        return faces[idx[counts == 1]]
