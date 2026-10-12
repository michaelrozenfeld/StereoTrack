"""Comparison with another tracker (Compare_Manual_vs_TM.m).

Neither system is treated as the truth. The comparison separates the
constant offset (the systems follow slightly different spots on the marker),
the disagreement after removing it, and each system's own precision; total
displacement start window -> end window; optional 3D with the same
calibration for both, so a calibration error favours neither.
Differences are THIS run (TM) minus the OTHER tracker (e.g. ProAnalyst).
"""
from __future__ import annotations

import datetime as _dt
import os
from dataclasses import dataclass

import numpy as np

from .calibration import OutputFrame, StereoCalibration
from .knownmotion import movmean_omitnan, radial_std
from .proanalyst import TxtTrack


@dataclass
class CompareSettings:
    other_name: str = "ProAnalyst"
    this_name: str = "StereoTrack"
    expected: float | None = 10.0
    fps: float | None = None
    start_window: tuple[int, int] | None = None   # inclusive frames; None = first 30 common frames (from frame 1)
    end_window: tuple[int, int] | None = None     # None = last 30
    jitter_window: int = 9
    max_lag: int = 10
    operator_time_min: tuple[float | None, float | None] = (None, None)
    calibration: StereoCalibration | None = None
    output_frame: OutputFrame | None = None


def agreement_stats(d: np.ndarray, v: np.ndarray) -> dict:
    idx = np.flatnonzero(v)
    dv = d[v]
    bias = dv.mean(0)
    sd = dv.std(0, ddof=1)
    r = np.linalg.norm(dv - bias, axis=1)
    i = int(np.argmax(r))
    return {"n": int(idx.size), "bias": bias, "sd": sd, "loaLow": bias - 1.96 * sd, "loaHigh": bias + 1.96 * sd,
            "rmsRaw": float(np.sqrt(np.mean(np.sum(dv ** 2, axis=1)))), "rmsResidual": float(np.sqrt(np.mean(r ** 2))),
            "medianResidual": float(np.median(r)), "p95Residual": float(np.percentile(r, 95, method="hazen")),   # MATLAB prctile
            "maxResidual": float(r[i]), "maxResidualRow": int(idx[i])}


def shift_rows(p, lag):
    q = np.full_like(p, np.nan)
    if lag >= 0:
        q[:len(p) - lag] = p[lag:]
    else:
        q[-lag:] = p[:len(p) + lag]
    return q


def track_from_run(R, m: int, cam_index: int, filled=False) -> TxtTrack:
    c = R.cams[cam_index]
    X, Y = c.xy(filled)
    fr = np.arange(c.n_frames)
    return TxtTrack(path=R.run_dir, frame=fr, time=fr / c.record_rate_hz, x=X[:, m], y=Y[:, m],
                    rate_hz=c.record_rate_hz, video=c.video_path, feature=R.point_names[m])


def compare(other: list[TxtTrack], this: list[TxtTrack], s: CompareSettings, out_dir: str) -> dict:
    """other, this: [Cam1, Cam2] tracks (Cam2 may be missing for a 2D comparison)."""
    ncam = min(len(other), len(this))
    allf = [t.frame for t in other[:ncam] + this[:ncam]]
    first, last = max(int(f.min()) for f in allf), min(int(f.max()) for f in allf)
    frames = np.arange(first, last + 1)
    n = frames.size
    A = [other[c].on_grid(frames) for c in range(ncam)]
    T = [this[c].on_grid(frames) for c in range(ncam)]
    systems = [A, T]
    sys_names = [s.other_name, s.this_name]
    cam_names = [f"Cam{c + 1}" for c in range(ncam)]
    valid_all = np.all(np.isfinite(np.hstack(A + T)), axis=1)
    fps = s.fps or this[0].rate_hz or other[0].rate_hz or 30.0
    sw = s.start_window or (first + 1, first + 30)
    ew = s.end_window or (last - 29, last)

    def win_idx(w):
        idx = np.arange(w[0], w[1] + 1) - first
        idx = idx[(idx >= 0) & (idx < n)]
        return idx[valid_all[idx]]

    sIdx, eIdx = win_idx(sw), win_idx(ew)
    if sIdx.size < 2 or eIdx.size < 2:
        raise ValueError("The start and end windows need at least 2 frames tracked by both systems in every camera.")
    win_text = (f"start frames {frames[sIdx[0]]}-{frames[sIdx[-1]]} ({sIdx.size} frames), "
                f"end frames {frames[eIdx[0]]}-{frames[eIdx[-1]]} ({eIdx.size} frames)")
    warnings = []
    for c in range(ncam):
        va, vt = os.path.basename(other[c].video.replace("\\", "/")), os.path.basename(this[c].video.replace("\\", "/"))
        if va and vt and va.lower() != vt.lower():
            warnings.append(f"{cam_names[c]}: the two systems name different videos ({s.other_name}: {va}, {s.this_name}: {vt}). "
                            "Make sure both tracked the same recording.")
        na, nt = len(other[c].frame), len(this[c].frame)
        if na != nt:
            warnings.append(f"{cam_names[c]}: {s.other_name} has {na} frames, {s.this_name} {nt}; only frames {first}-{last} are compared.")
        for w, nm in ((sIdx, "start"), (eIdx, "end")):
            h = w.size // 2
            drift = np.linalg.norm(T[c][w[h:]].mean(0) - T[c][w[:h]].mean(0))
            if drift > 0.5:
                warnings.append(f"{cam_names[c]}: the point moves {drift:.2f} px within the {nm} window. Choose frames where it is still.")

    cams = []
    for c in range(ncam):
        v = np.all(np.isfinite(np.hstack([A[c], T[c]])), axis=1)
        d = T[c] - A[c]
        st = agreement_stats(d, v)
        lags = np.arange(-s.max_lag, s.max_lag + 1)
        lag_rms = np.full(lags.size, np.nan)
        for i, lg in enumerate(lags):
            dl = T[c] - shift_rows(A[c], lg)
            vv = np.all(np.isfinite(dl), axis=1)
            if vv.sum() > 10:
                lag_rms[i] = np.sqrt(np.mean(np.sum((dl[vv] - dl[vv].mean(0)) ** 2, axis=1)))
        best = int(lags[np.nanargmin(lag_rms)]) if np.isfinite(lag_rms).any() else 0
        prec, disp = [], np.zeros((2, 2))
        for si, sysv in enumerate(systems):
            p = sysv[c]
            dd = np.diff(p, axis=0)
            prec.append({"noiseStart": radial_std(p[sIdx]), "noiseEnd": radial_std(p[eIdx]),
                         "jitter": float(np.sqrt(np.nanmean(np.linalg.norm(p - movmean_omitnan(p, s.jitter_window), axis=1) ** 2))),
                         "heldPct": float(100 * np.mean(np.all(dd == 0, axis=1))),
                         "secondDiff": float(np.sqrt(np.nanmean(np.sum((p[2:] - 2 * p[1:-1] + p[:-2]) ** 2, axis=1)) / 6))})
            disp[si] = p[eIdx].mean(0) - p[sIdx].mean(0)
        cams.append({"name": cam_names[c], "diff": d, "residual": d - st["bias"], "stats": st, "lags": lags, "lagRMS": lag_rms,
                     "bestLag": best, "offsetStart": d[sIdx].mean(0), "offsetEnd": d[eIdx].mean(0), "precision": prec,
                     "displacement": disp})
        if best != 0:
            warnings.append(f"{cam_names[c]}: the tracks agree best when shifted by {best:+d} frames (positive = {s.other_name} late). "
                            "Check the frame numbering of the two exports.")

    c3 = None
    cal = s.calibration
    units = cal.units if cal else ""
    if cal is not None and ncam == 2:
        of = s.output_frame or OutputFrame()
        P = [np.full((n, 3), np.nan), np.full((n, 3), np.nan)]
        epi, rep = [np.full(n, np.nan), np.full(n, np.nan)], [np.full(n, np.nan), np.full(n, np.nan)]
        noise3, disp3 = np.zeros((2, 2)), np.zeros((2, 3))
        for si, sysv in enumerate(systems):
            p1, p2 = sysv[0], sysv[1]
            v = np.all(np.isfinite(np.hstack([p1, p2])), axis=1)
            W, rep[si][v] = cal.triangulate(p1[v], p2[v])
            P[si][v] = of.from_camera(W)
            epi[si][v] = cal.epipolar_distance(p1[v], p2[v])
            noise3[si] = [radial_std(P[si][sIdx]), radial_std(P[si][eIdx])]
            disp3[si] = P[si][eIdx].mean(0) - P[si][sIdx].mean(0)
        d3 = P[1] - P[0]
        st3 = agreement_stats(d3, np.all(np.isfinite(d3), axis=1))
        c3 = {"P": P, "diff": d3, "residual": d3 - st3["bias"], "stats": st3, "epipolarPx": epi, "reprojectionPx": rep,
              "noise": noise3, "displacement": disp3}
        em = [np.nanmedian(e) for e in epi]
        if max(em) > 5:
            warnings.append(f"Median epipolar distance is {em[0]:.1f} px ({s.other_name}) / {em[1]:.1f} px ({s.this_name}): the calibration "
                            "does not match these videos, so absolute 3D distances are not trustworthy for EITHER system. The 3D comparison "
                            "between them is still fair (same calibration), but compare the displacement with the commanded one with care.")

    os.makedirs(out_dir, exist_ok=True)
    L = _summary(s, other, this, cams, c3, frames, n, valid_all, win_text, warnings, units, first, last)
    with open(os.path.join(out_dir, "Comparison_Summary.txt"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(L) + "\n")
    _tables(out_dir, s, cams, c3, frames, fps, A, T, sIdx, eIdx, units)
    _figures(out_dir, s, cams, c3, frames, A, T, sIdx, units)
    return {"out_dir": out_dir, "cams": cams, "threeD": c3, "warnings": warnings, "summary": L, "frames": frames}


def _summary(s, other, this, cams, c3, frames, n, valid_all, win_text, warnings, units, first, last):
    on, tn = s.other_name, s.this_name
    L = [f"StereoTrack tracker comparison, {_dt.datetime.now():%Y-%m-%d %H:%M:%S}", "", "INPUT FILES"]
    for c in range(len(cams)):
        L += [f"  Cam{c + 1} {on:<10} : {other[c].path}", f"                  video: {other[c].video}",
              f"  Cam{c + 1} {tn:<10} : {this[c].path}", f"                  video: {this[c].video}"]
    if s.calibration:
        L.append("  Calibration: " + (s.calibration.source or "(run calibration)"))
    L += [f"  Frames compared: {first}-{last} ({n} frames, {int(valid_all.sum())} with all tracks)", "  Windows: " + win_text,
          f"  Differences are {tn} - {on}. Frame numbers are ProAnalyst numbers (first frame = 0).", "",
          "1. TOTAL DISPLACEMENT (mean of end window - mean of start window)"]
    for c in cams:
        m = np.linalg.norm(c["displacement"], axis=1)
        L.append(f"   {c['name']}  {on} {m[0]:9.3f} px   {tn} {m[1]:9.3f} px   {tn} - {on} {m[1] - m[0]:+.3f} px "
                 f"({100 * (m[1] - m[0]) / m[0]:+.2f} %)")
    if c3:
        m = np.linalg.norm(c3["displacement"], axis=1)
        L.append(f"   3D    {on} {m[0]:9.4f} {units}  {tn} {m[1]:9.4f} {units}  {tn} - {on} {m[1] - m[0]:+.4f} {units}")
        if s.expected:
            e = s.expected
            L.append(f"         commanded {e:.4f} {units}: error {on} {m[0] - e:+.4f} ({100 * (m[0] - e) / e:+.2f} %), "
                     f"{tn} {m[1] - e:+.4f} ({100 * (m[1] - e) / e:+.2f} %)")
    L += ["", f"2. FRAME ALIGNMENT (shift that minimises the disagreement; positive = {on} late)"]
    for c in cams:
        i0 = int(np.flatnonzero(c["lags"] == 0)[0])
        L.append(f"   {c['name']}: best lag {c['bestLag']:+d} frames (RMS {np.nanmin(c['lagRMS']):.3f} px; at lag 0 {c['lagRMS'][i0]:.3f} px)")
    L += ["", "3. 2D AGREEMENT PER CAMERA (px)"]
    for c in cams:
        st = c["stats"]
        L += [f"   {c['name']} ({st['n']} frames)",
              f"      offset (constant difference)  x {st['bias'][0]:+.3f}  y {st['bias'][1]:+.3f}   |offset| {np.linalg.norm(st['bias']):.3f}",
              f"      limits of agreement           x {st['loaLow'][0]:+.3f} to {st['loaHigh'][0]:+.3f}   y {st['loaLow'][1]:+.3f} to {st['loaHigh'][1]:+.3f}",
              f"      RMS distance raw              {st['rmsRaw']:.3f}",
              f"      offset removed: RMS {st['rmsResidual']:.3f}, median {st['medianResidual']:.3f}, 95th pct {st['p95Residual']:.3f}, "
              f"max {st['maxResidual']:.3f} at frame {frames[st['maxResidualRow']]}",
              f"      offset in start window ({c['offsetStart'][0]:+.2f}, {c['offsetStart'][1]:+.2f}), end window "
              f"({c['offsetEnd'][0]:+.2f}, {c['offsetEnd'][1]:+.2f}): change ({c['offsetEnd'][0] - c['offsetStart'][0]:+.2f}, "
              f"{c['offsetEnd'][1] - c['offsetStart'][1]:+.2f})"]
    L += ["", "4. PRECISION OF EACH SYSTEM (px)"]
    for c in cams:
        for nm, pr in zip((on, tn), c["precision"]):
            L.append(f"   {c['name']} {nm:<10} noise start {pr['noiseStart']:.3f}, end {pr['noiseEnd']:.3f}   jitter {pr['jitter']:.3f}   "
                     f"2nd-difference {pr['secondDiff']:.3f}   held frames {pr['heldPct']:.1f} %")
    if c3:
        st = c3["stats"]
        L += ["", f"5. 3D ({units}, same calibration for both systems)",
              f"   epipolar median: {on} {np.nanmedian(c3['epipolarPx'][0]):.2f} px, {tn} {np.nanmedian(c3['epipolarPx'][1]):.2f} px   "
              f"reprojection median: {on} {np.nanmedian(c3['reprojectionPx'][0]):.2f} px, {tn} {np.nanmedian(c3['reprojectionPx'][1]):.2f} px",
              f"   offset X {st['bias'][0]:+.4f}  Y {st['bias'][1]:+.4f}  Z {st['bias'][2]:+.4f}   |offset| {np.linalg.norm(st['bias']):.4f}",
              f"   offset removed: RMS {st['rmsResidual']:.4f}, median {st['medianResidual']:.4f}, 95th pct {st['p95Residual']:.4f}, "
              f"max {st['maxResidual']:.4f} at frame {frames[st['maxResidualRow']]}",
              f"   noise (start / end window): {on} {c3['noise'][0, 0]:.4f} / {c3['noise'][0, 1]:.4f}, {tn} {c3['noise'][1, 0]:.4f} / {c3['noise'][1, 1]:.4f}"]
    L += ["", "6. OPERATOR TIME"]
    ot = s.operator_time_min
    L.append("   not entered" if all(v is None for v in ot) else f"   {on} {ot[0] or float('nan'):.1f} min, {tn} {ot[1] or float('nan'):.1f} min")
    L += ["", "WARNINGS"] + (["   none"] if not warnings else ["   - " + w for w in warnings])
    L += ["", "HOW TO READ THIS", "  Section 1 is the result: both systems should give the same displacement.",
          "  The offset is the difference between the spots the two systems follow on the marker. A constant offset",
          "  cancels out of the displacement; a change between the start and end windows (section 3) does not.",
          "  The disagreement with the offset removed is the real difference between the systems. Compare it with each",
          "  system's own precision (section 4).",
          "  In 3D both systems share the same calibration, so a calibration error affects both and favours neither."]
    return L


def _write(path, hdr, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(hdr) + "\n")
        for r in rows:
            f.write(",".join(v if isinstance(v, str) else ("NaN" if v is None or not np.isfinite(v) else f"{v:.10g}") for v in r) + "\n")


def _tables(out, s, cams, c3, frames, fps, A, T, sIdx, eIdx, units):
    on, tn = s.other_name, s.this_name
    rows = []
    for c in cams:
        st, pa, pt = c["stats"], c["precision"][0], c["precision"][1]
        rows.append([c["name"], st["n"], *st["bias"], np.nan, float(np.linalg.norm(st["bias"])), *st["sd"], np.nan, st["rmsRaw"],
                     st["rmsResidual"], st["medianResidual"], st["p95Residual"], st["maxResidual"], int(frames[st["maxResidualRow"]]),
                     c["bestLag"], np.mean([pa["noiseStart"], pa["noiseEnd"]]), np.mean([pt["noiseStart"], pt["noiseEnd"]]),
                     pa["jitter"], pt["jitter"], pa["heldPct"], pt["heldPct"], "px"])
    if c3:
        st = c3["stats"]
        rows.append(["3D", st["n"], *st["bias"], float(np.linalg.norm(st["bias"])), *st["sd"], st["rmsRaw"], st["rmsResidual"],
                     st["medianResidual"], st["p95Residual"], st["maxResidual"], int(frames[st["maxResidualRow"]]), np.nan,
                     c3["noise"][0].mean(), c3["noise"][1].mean(), np.nan, np.nan, np.nan, np.nan, units])
    _write(os.path.join(out, "Comparison_Metrics.csv"),
           ["Space", "N", "OffsetX", "OffsetY", "OffsetZ", "OffsetMagnitude", "SD_X", "SD_Y", "SD_Z", "RMS_Raw", "RMS_OffsetRemoved",
            "Median_OffsetRemoved", "P95_OffsetRemoved", "Max_OffsetRemoved", "MaxFrame", "BestLagFrames", f"{on}_StillNoise",
            f"{tn}_StillNoise", f"{on}_Jitter", f"{tn}_Jitter", f"{on}_HeldPct", f"{tn}_HeldPct", "Units"], rows)
    rows = []
    for c in cams:
        dA, dT = c["displacement"]
        rows.append([c["name"], *dA, np.nan, float(np.linalg.norm(dA)), *dT, np.nan, float(np.linalg.norm(dT)),
                     float(np.linalg.norm(dT) - np.linalg.norm(dA)), np.nan, np.nan, np.nan, "px"])
    if c3:
        dA, dT = c3["displacement"]
        e = s.expected if s.expected else np.nan
        rows.append(["3D", *dA, float(np.linalg.norm(dA)), *dT, float(np.linalg.norm(dT)), float(np.linalg.norm(dT) - np.linalg.norm(dA)),
                     e, float(np.linalg.norm(dA)) - e, float(np.linalg.norm(dT)) - e, units])
    _write(os.path.join(out, "Comparison_Displacement.csv"),
           ["Space", f"{on}_dX", f"{on}_dY", f"{on}_dZ", f"{on}_Total", f"{tn}_dX", f"{tn}_dY", f"{tn}_dZ", f"{tn}_Total",
            f"{tn}_minus_{on}", "Commanded", f"{on}_Error", f"{tn}_Error", "Units"], rows)
    hdr = ["Frame", "Time_s"]
    cols = [frames.astype(float), frames / fps]
    for ci, c in enumerate(cams):
        nm = c["name"]
        hdr += [f"{nm}_{on}_X_px", f"{nm}_{on}_Y_px", f"{nm}_{tn}_X_px", f"{nm}_{tn}_Y_px", f"{nm}_Diff_X_px", f"{nm}_Diff_Y_px",
                f"{nm}_DiffOffsetRemoved_px"]
        cols += [A[ci][:, 0], A[ci][:, 1], T[ci][:, 0], T[ci][:, 1], c["diff"][:, 0], c["diff"][:, 1], np.linalg.norm(c["residual"], axis=1)]
    if c3:
        for nm, P in ((on, c3["P"][0]), (tn, c3["P"][1])):
            hdr += [f"{nm}_X_{units}", f"{nm}_Y_{units}", f"{nm}_Z_{units}"]
            cols += [P[:, 0], P[:, 1], P[:, 2]]
        hdr += [f"Diff_X_{units}", f"Diff_Y_{units}", f"Diff_Z_{units}", f"DiffOffsetRemoved_{units}", f"{on}_Epipolar_px", f"{tn}_Epipolar_px"]
        cols += [c3["diff"][:, 0], c3["diff"][:, 1], c3["diff"][:, 2], np.linalg.norm(c3["residual"], axis=1), c3["epipolarPx"][0], c3["epipolarPx"][1]]
    inS = np.isin(np.arange(frames.size), sIdx).astype(float)
    inE = np.isin(np.arange(frames.size), eIdx).astype(float)
    hdr += ["InStartWindow", "InEndWindow"]
    cols += [inS, inE]
    from .reconstruct import write_csv
    write_csv(os.path.join(out, "Comparison_PerFrame.csv"), hdr, np.column_stack(cols), int_cols=("Frame", "InStartWindow", "InEndWindow"))


def _figures(out, s, cams, c3, frames, A, T, sIdx, units):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    on, tn = s.other_name, s.this_name
    cols = [(0.85, 0.33, 0.10), (0, 0.45, 0.74)]
    for ci, c in enumerate(cams):
        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        for a in range(2):
            axs[a].plot(frames, A[ci][:, a], color=cols[0], lw=0.9, label=on)
            axs[a].plot(frames, T[ci][:, a], color=cols[1], lw=0.9, label=tn)
            axs[a].set_ylabel("xy"[a] + " (px)"); axs[a].legend()
        axs[2].plot(frames, c["diff"], lw=0.8); axs[2].legend(["x", "y"])
        for a in range(2):
            axs[2].axhline(c["stats"]["bias"][a], ls="--", lw=0.8, color=cols[1 - a])
        axs[2].set_ylabel(f"{tn} - {on} (px)"); axs[2].set_xlabel("Frame")
        for ax in axs:
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"{c['name']}: {on} vs {tn}")
        fig.savefig(os.path.join(out, f"Tracks2D_{c['name']}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    fig, axs = plt.subplots(len(cams), 2, figsize=(10, 4 * len(cams)), squeeze=False)
    for ci, c in enumerate(cams):
        for a in range(2):
            ax = axs[ci, a]
            mn = (A[ci][:, a] + T[ci][:, a]) / 2
            ax.scatter(mn, c["diff"][:, a], s=4, color=cols[1], alpha=0.4)
            st = c["stats"]
            for v, ls in ((st["bias"][a], "--"), (st["loaLow"][a], ":"), (st["loaHigh"][a], ":")):
                ax.axhline(v, ls=ls, color="k", lw=0.9)
            ax.set_title(f"{c['name']} {'xy'[a]}"); ax.set_xlabel(f"mean {'xy'[a]} (px)"); ax.set_ylabel(f"{tn} - {on} (px)")
            ax.grid(True, alpha=0.3)
    fig.suptitle("Bland-Altman: difference against mean (dashed: offset, dotted: offset ± 1.96 SD)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "BlandAltman.png"), dpi=150); plt.close(fig)
    nT = len(cams) + (1 if c3 else 0)
    fig, axs = plt.subplots(nT, 1, figsize=(11, 3 * nT), sharex=True, squeeze=False)
    for ci, c in enumerate(cams):
        for si, P in enumerate((A[ci], T[ci])):
            axs[ci, 0].plot(frames, np.linalg.norm(P - P[sIdx].mean(0), axis=1), color=cols[si], lw=0.9, label=(on, tn)[si])
        axs[ci, 0].set_ylabel(f"{c['name']} (px)"); axs[ci, 0].legend(); axs[ci, 0].grid(True, alpha=0.3)
    if c3:
        ax = axs[-1, 0]
        for si, P in enumerate(c3["P"]):
            ax.plot(frames, np.linalg.norm(P - np.nanmean(P[sIdx], 0), axis=1), color=cols[si], lw=0.9, label=(on, tn)[si])
        if s.expected:
            ax.axhline(s.expected, ls="--", color="k", lw=0.8)
        ax.set_ylabel(f"3D ({units})"); ax.legend(); ax.grid(True, alpha=0.3)
    axs[-1, 0].set_xlabel("Frame")
    fig.suptitle("Displacement from the start position")
    fig.savefig(os.path.join(out, "Displacement.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
