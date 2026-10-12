"""Quality-control figures (TM_Step2 saveQCFigures) and the mk04 3D figures,
drawn with matplotlib's Agg backend (no window needed)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .overlays import point_color  # noqa: E402


def _colors(n):
    return [point_color(i) for i in range(n)]


def _save(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_qc_figures(run_dir: str, R, first_frames: list | None = None):
    names = R.point_names
    cols = _colors(len(names))
    for ci, c in enumerate(R.cams):
        fig, ax = plt.subplots(figsize=(12, 6.75))
        if first_frames and first_frames[ci] is not None:
            ax.imshow(first_frames[ci][..., ::-1], extent=(0.5, first_frames[ci].shape[1] + 0.5,
                                                           first_frames[ci].shape[0] + 0.5, 0.5))
        for m, name in enumerate(names):
            ax.plot(c.X[:, m], c.Y[:, m], lw=1, color=cols[m], label=name)
        ax.legend(loc="upper right")
        ax.set_title(f"Camera {c.camera}: raw tracks over the first frame")
        ax.set_axis_off()
        _save(fig, os.path.join(run_dir, f"QC_Trajectories_Cam{c.camera}.png"))

    fig, axs = plt.subplots(len(R.cams), 1, figsize=(12, 3.6 * len(R.cams)), squeeze=False)
    for ci, c in enumerate(R.cams):
        ax = axs[ci, 0]
        for m, name in enumerate(names):
            ax.plot(np.arange(c.n_frames), c.peakNCC[:, m], lw=0.8, color=cols[m], label=name)
        thr = c.config.get("params", {}).get("nccMin", 0.7)
        ax.axhline(thr, ls="--", color="r", lw=1)
        ax.set_xlabel("Frame"); ax.set_ylabel("Peak NCC")
        lo = np.nanmin(c.peakNCC) if np.isfinite(c.peakNCC).any() else 0
        ax.set_ylim(min(0, lo), 1.0)
        ax.set_title(f"Camera {c.camera} peak normalized cross-correlation"); ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left")
    _save(fig, os.path.join(run_dir, "QC_PeakNCC.png"))

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([(0.85, 0.85, 0.85), (0, 0.45, 0.74), (0.85, 0.33, 0.1)])
    fig, axs = plt.subplots(len(R.cams), 1, figsize=(12, 1.2 + 0.5 * len(names) * len(R.cams) + 1.5), squeeze=False)
    for ci, c in enumerate(R.cams):
        ax = axs[ci, 0]
        im = ax.imshow(c.templateSource.T.astype(float), aspect="auto", cmap=cmap, vmin=-0.5, vmax=2.5,
                       interpolation="nearest", extent=(-0.5, c.n_frames - 0.5, len(names) - 0.5, -0.5))
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.set_xlabel("Frame")
        ax.set_title(f"Camera {c.camera} template source (update mode: {c.config.get('params', {}).get('updateMode', '')})")
        cb = fig.colorbar(im, ax=ax, ticks=[0, 1, 2]); cb.ax.set_yticklabels(["none (NaN)", "original", "current"])
    _save(fig, os.path.join(run_dir, "QC_TemplateSource.png"))

    if R.stereo:
        for arr, thr, label, fname in ((R.epipolarPx, R.params.get("epiThresholdPx", 5), "Epipolar distance (px)", "QC_EpipolarError.png"),
                                       (R.reprojectionPx, R.params.get("reprojThresholdPx", 2),
                                        "Reprojection error (px, raw pixels as mk04)", "QC_ReprojectionError.png")):
            fig, ax = plt.subplots(figsize=(12, 4))
            for m, name in enumerate(names):
                ax.plot(np.arange(arr.shape[0]), arr[:, m], lw=0.8, color=cols[m], label=name)
            ax.axhline(thr, ls="--", color="r", lw=1)
            ax.set_xlabel("Frame"); ax.set_ylabel(label); ax.set_title(label); ax.grid(True, alpha=0.3); ax.legend()
            _save(fig, os.path.join(run_dir, fname))


def save_3d_figures(out_dir: str, recon: dict, units: str = "mm", dpi: int = 200):
    """mk04's figures: 3D, X-Y, X-Z, Z-Y trajectories and position vs time.
    recon: {name: dict(frame, time, X, Y, Z)}."""
    names = list(recon)
    cols = _colors(len(names))
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection="3d")
    for i, n in enumerate(names):
        r = recon[n]
        ax.plot(r["X"], r["Y"], r["Z"], lw=1.2, color=cols[i], label=n)
    ax.set_xlabel(f"X ({units})"); ax.set_ylabel(f"Y ({units})"); ax.set_zlabel(f"Z ({units})")
    ax.set_title("Stereo reconstructed 3D feature trajectories"); ax.legend()
    _equal_3d(ax, [recon[n] for n in names])
    _save(fig, os.path.join(out_dir, "3D_Trajectories.png"), dpi)
    for a, b, fname in (("X", "Y", "XY_Trajectories"), ("X", "Z", "XZ_Trajectories"), ("Z", "Y", "ZY_Trajectories")):
        fig, ax = plt.subplots(figsize=(7, 6))
        for i, n in enumerate(names):
            ax.plot(recon[n][a], recon[n][b], lw=1.2, color=cols[i], label=n)
        ax.set_xlabel(f"{a} ({units})"); ax.set_ylabel(f"{b} ({units})"); ax.set_aspect("equal", "datalim")
        ax.grid(True, alpha=0.3); ax.legend(); ax.set_title(f"Stereo reconstructed {a}-{b} trajectories")
        _save(fig, os.path.join(out_dir, fname + ".png"), dpi)
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for j, a in enumerate("XYZ"):
        for i, n in enumerate(names):
            axs[j].plot(recon[n]["time"], recon[n][a], lw=1.1, color=cols[i], label=n)
        axs[j].set_ylabel(f"{a} ({units})"); axs[j].grid(True, alpha=0.3); axs[j].set_title(f"{a} position vs time")
        axs[j].legend(loc="best")
    axs[-1].set_xlabel("Time (s)")
    _save(fig, os.path.join(out_dir, "Position_vs_Time.png"), dpi)


def _equal_3d(ax, recs):
    pts = np.vstack([np.column_stack([r["X"], r["Y"], r["Z"]]) for r in recs if len(r["X"])]) if recs else np.zeros((0, 3))
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        return
    c = (pts.max(0) + pts.min(0)) / 2
    h = max((pts.max(0) - pts.min(0)).max() / 2, 1e-9)
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(c[2] - h, c[2] + h)
