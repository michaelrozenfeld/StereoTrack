"""Known-motion check (Known_Motion_Verification.m / TM_Step4_KnownMotion).

Rest periods are found from the 2D tracks (or given by hand); each move is
the distance between the mean 3D positions of consecutive rest periods,
compared with the commanded distance. Also reports what can be checked
without trusting the calibration: 2D noise at rest, camera synchronization
(halfway crossing frame) and path straightness.
"""
from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass, field

import numpy as np
from .calibration import OutputFrame, StereoCalibration
from .gapfill import nan_runs


@dataclass
class KnownMotionSettings:
    points: list[str]
    expected: list[float] = field(default_factory=list)    # one value for all moves, or one per move
    rest_ranges: list[tuple[int, int]] = field(default_factory=list)   # empty = automatic
    smooth_window: int = 9
    min_rest: int = 30
    threshold_fraction: float = 0.1
    calibration: StereoCalibration | None = None           # None = the run's
    output_frame: OutputFrame | None = None

    @staticmethod
    def parse_expected(text: str) -> list[float]:
        return [float(v) for v in re.split(r"[,\s;]+", text.strip()) if v]

    @staticmethod
    def parse_ranges(text: str) -> list[tuple[int, int]]:
        return [tuple(sorted((int(a), int(b)))) for a, b in re.findall(r"(\d+)\s*-\s*(\d+)", text)]


def radial_std(p: np.ndarray) -> float:
    """Root of the summed per-axis variances: spread of a cloud of points."""
    p = p[np.all(np.isfinite(p), axis=1)]
    return float(np.sqrt(np.sum(np.var(p, axis=0, ddof=1)))) if len(p) > 1 else float("nan")


def movmean_omitnan(a: np.ndarray, w: int) -> np.ndarray:
    """MATLAB movmean(a, w, 1, 'omitnan') with shrinking windows at the ends."""
    a = np.asarray(a, float)
    ok = np.isfinite(a)
    v = np.where(ok, a, 0.0)
    n = a.shape[0]
    # centred window; for even w MATLAB takes one more element before than after
    kb = w // 2
    ka = w - 1 - kb
    cs = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(v, axis=0)])
    cn = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(ok, axis=0)])
    lo = np.clip(np.arange(n) - kb, 0, n)
    hi = np.clip(np.arange(n) + ka + 1, 0, n)
    s = cs[hi] - cs[lo]
    c = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan)


def halfway_frame(p, a, b, idx) -> float:
    """Fractional row index at which p first crosses halfway from a to b."""
    d = b - a
    if np.linalg.norm(d) == 0 or len(idx) < 2:
        return float("nan")
    s = ((p[idx] - a) @ d) / (d @ d)
    for j in range(1, len(idx)):
        if np.isfinite(s[j - 1]) and np.isfinite(s[j]) and s[j - 1] < 0.5 <= s[j]:
            return float(idx[j - 1] + (0.5 - s[j - 1]) / (s[j] - s[j - 1]) * (idx[j] - idx[j - 1]))
    return float("nan")


def analyse_point(R, m: int, s: KnownMotionSettings, cal: StereoCalibration, of: OutputFrame) -> dict:
    name = R.point_names[m]
    n = R.n_common
    frames = np.arange(n)
    warnings = []
    px = [np.column_stack([c.X[:n, m], c.Y[:n, m]]) for c in R.cams]
    valid = np.all(np.isfinite(np.hstack(px)), axis=1)
    if valid.sum() < 2 * s.min_rest:
        return {"name": name, "frames": np.zeros(0), "warnings": ["Too few frames tracked in both cameras for this point; skipped."]}
    epi = np.full(n, np.nan)
    rep = np.full(n, np.nan)
    epi[valid] = cal.epipolar_distance(px[0][valid], px[1][valid])
    P = np.full((n, 3), np.nan)
    Pu = np.full((n, 3), np.nan)
    W, rep[valid] = cal.triangulate(px[0][valid], px[1][valid])
    P[valid] = of.from_camera(W)
    Wu, _ = cal.triangulate(cal.undistort(px[0][valid], 1), cal.undistort(px[1][valid], 2))
    Pu[valid] = of.from_camera(Wu)

    speed = np.zeros(n)
    range2d = 0.0
    for c in range(2):
        ps = movmean_omitnan(px[c], s.smooth_window)
        speed = np.maximum(speed, np.concatenate([[0], np.linalg.norm(np.diff(ps, axis=0), axis=1)]))
        med = np.median(px[c][valid], axis=0)
        range2d = max(range2d, float(np.max(np.linalg.norm(px[c][valid] - med, axis=1))))
    speed[~valid] = np.nan
    peak = float(np.percentile(speed[valid], 99.5, method="hazen"))   # MATLAB prctile
    thr = s.threshold_fraction * peak
    is_static = range2d < 1

    segs = []
    if s.rest_ranges:
        for a, b in s.rest_ranges:
            idx = np.arange(a, b + 1)
            idx = idx[(idx >= 0) & (idx < n)]
            idx = idx[valid[idx]]
            if len(idx) >= 5:
                segs.append(idx)
            else:
                warnings.append(f"Rest range {a}-{b} has fewer than 5 tracked frames; ignored.")
        detection = "manual ranges"
    elif is_static:
        segs = [np.flatnonzero(valid)]
        detection = "automatic: still video (under 1 px of motion), one rest period"
    else:
        with np.errstate(invalid="ignore"):
            runs = nan_runs(valid & (speed <= thr))
        trim = s.smooth_window
        for r0, r1 in runs:
            a, b = r0 + trim, r1 - trim
            if r1 - r0 + 1 >= s.min_rest and b - a + 1 >= 5:
                segs.append(np.arange(a, b + 1))
        k = 0
        while k < len(segs) - 1:
            jump = noise = 0.0
            for c in range(2):
                jump = max(jump, float(np.linalg.norm(px[c][segs[k + 1]].mean(0) - px[c][segs[k]].mean(0))))
                noise = max(noise, radial_std(px[c][segs[k]]), radial_std(px[c][segs[k + 1]]))
            if jump < max(0.2, 5 * noise):
                segs[k] = np.concatenate([segs[k], segs[k + 1]])
                del segs[k + 1]
            else:
                k += 1
        detection = (f"automatic: speed <= {thr:.3g} px/frame ({s.threshold_fraction:.2f} x peak {peak:.3g}), smoothing "
                     f"{s.smooth_window}, min rest {s.min_rest} frames, {trim} frames trimmed from each end")
    if not segs:
        warnings.append("No rest periods found. Enter rest frame ranges by hand, or lower the minimum rest length.")

    rest = []
    for idx in segs:
        rest.append({"frames": frames[idx], "mean3D": P[idx].mean(0), "mean3Du": Pu[idx].mean(0),
                     "noise3D": radial_std(P[idx]), "mean2D": np.vstack([px[0][idx].mean(0), px[1][idx].mean(0)]),
                     "noise2D": [radial_std(px[0][idx]), radial_std(px[1][idx])]})
    n_move = max(len(segs) - 1, 0)
    exp = s.expected
    compare = bool(exp) and (len(exp) == 1 or len(exp) == n_move)
    if exp and not compare:
        warnings.append(f"{len(exp)} commanded distances given but {n_move} moves found; no comparison made. "
                        "Check the rest periods in the figure.")
    moves = []
    for k in range(n_move):
        a3, b3 = rest[k]["mean3D"], rest[k + 1]["mean3D"]
        d = b3 - a3
        mv = {"fromRest": k + 1, "toRest": k + 2, "measured": float(np.linalg.norm(d)),
              "measuredUndist": float(np.linalg.norm(rest[k + 1]["mean3Du"] - rest[k]["mean3Du"])),
              "direction": d / np.linalg.norm(d)}
        mv["angleToMove1_deg"] = float(np.degrees(np.arccos(min(abs(mv["direction"] @ moves[0]["direction"]) if moves else 1.0, 1.0))))
        if compare:
            e = exp[0] if len(exp) == 1 else exp[k]
            mv.update(expected=e, error=mv["measured"] - e, errorPct=100 * (mv["measured"] - e) / e, scale=mv["measured"] / e)
        else:
            mv.update(expected=np.nan, error=np.nan, errorPct=np.nan, scale=np.nan)
        span = np.arange(segs[k][-1], segs[k + 1][0] + 1)
        sv = span[valid[span]]
        if len(sv):
            v = P[sv] - a3
            perp = np.linalg.norm(v - np.outer(v @ mv["direction"], mv["direction"]), axis=1)
            mv["straightRMS"], mv["straightMax"] = float(np.sqrt(np.mean(perp ** 2))), float(perp.max())
        else:
            mv["straightRMS"] = mv["straightMax"] = np.nan
        t1 = halfway_frame(px[0], rest[k]["mean2D"][0], rest[k + 1]["mean2D"][0], span)
        t2 = halfway_frame(px[1], rest[k]["mean2D"][1], rest[k + 1]["mean2D"][1], span)
        mv.update(halfwayFrameCam1=t1, halfwayFrameCam2=t2, syncOffsetFrames=t2 - t1,
                  restBefore=(int(frames[segs[k][0]]), int(frames[segs[k][-1]])),
                  restAfter=(int(frames[segs[k + 1][0]]), int(frames[segs[k + 1][-1]])))
        moves.append(mv)
    epi_med = float(np.nanmedian(epi))
    epi_thr = R.params.get("epiThresholdPx", 5)
    if epi_med > epi_thr:
        warnings.append(f"Median epipolar distance {epi_med:.2f} px is above {epi_thr:.2f} px: this calibration does not match "
                        "the rig that recorded the videos (cameras moved, refocused or remounted). Measured distances are not trustworthy.")
    if moves and any(abs(mv["syncOffsetFrames"]) > 0.5 for mv in moves if np.isfinite(mv["syncOffsetFrames"])):
        warnings.append(f"The cameras see a move up to {np.nanmax([abs(mv['syncOffsetFrames']) for mv in moves]):.2f} frames apart: "
                        "check that both videos start on the same frame.")
    if moves and any(abs(mv["measured"] - mv["measuredUndist"]) > 0.01 for mv in moves):
        warnings.append(f"Raw and undistorted triangulation differ by up to "
                        f"{max(abs(mv['measured'] - mv['measuredUndist']) for mv in moves):.3f} {cal.units} per move: lens distortion matters at this accuracy.")
    if (~valid).sum():
        warnings.append(f"{int((~valid).sum())} of {n} frames excluded because the point was not tracked in both cameras.")
    return {"name": name, "frames": frames, "valid": valid, "P": P, "Pundist": Pu, "px": px, "epipolarPx": epi,
            "reprojectionPx": rep, "speed": speed, "restThreshold": thr, "detection": detection, "rest": rest,
            "moves": moves, "warnings": warnings, "isStatic": is_static, "segs": segs, "compare": compare}


def run(R, s: KnownMotionSettings, progress=None, cancel=None) -> dict:
    cal = s.calibration or R.calibration_object()
    if cal is None or len(R.cams) != 2:
        raise ValueError("The known-motion check needs two cameras and a stereo calibration.")
    of = s.output_frame or OutputFrame.from_dict(R.output_frame)
    ts = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = os.path.join(R.run_dir, "analyses", "KnownMotion_" + ts)
    os.makedirs(out, exist_ok=True)
    pts = [analyse_point(R, R.point_names.index(p), s, cal, of) for p in s.points]
    units = cal.units
    rows = []
    for pt in pts:
        for i, mv in enumerate(pt.get("moves", [])):
            rows.append([pt["name"], i + 1, *mv["restBefore"], *mv["restAfter"], mv["expected"], mv["measured"],
                         mv["measuredUndist"], mv["error"], mv["errorPct"], mv["scale"], *mv["direction"],
                         mv["angleToMove1_deg"], mv["straightRMS"], mv["straightMax"], mv["syncOffsetFrames"]])
    if rows:
        hdr = ["Point", "Move", "RestBefore_first", "RestBefore_last", "RestAfter_first", "RestAfter_last", "Expected",
               "Measured", "MeasuredUndistorted", "Error", "ErrorPct", "Scale", "DirX", "DirY", "DirZ",
               "AngleToMove1_deg", "StraightnessRMS", "StraightnessMax", "SyncOffsetFrames"]
        with open(os.path.join(out, "KnownMotion_Moves.csv"), "w", encoding="utf-8") as f:
            f.write(",".join(hdr) + "\n")
            for r in rows:
                f.write(",".join(str(v) if isinstance(v, (str, int)) else ("NaN" if not np.isfinite(v) else f"{v:.10g}") for v in r) + "\n")
    _figures(out, pts, units)
    epi_thr = R.params.get("epiThresholdPx", 5)
    commanded = ", ".join(f"{v:g}" for v in s.expected) + f" {units}" if s.expected else "none (no comparison)"
    L = [f"StereoTrack known-motion summary, {_dt.datetime.now():%Y-%m-%d %H:%M:%S}", "",
         "Run           : " + R.run_dir, "Calibration   : " + (cal.source or "(run calibration)"),
         "Tracks        : raw (frames not tracked in both cameras excluded)", "Commanded     : " + commanded,
         f"XYZ frame     : Y -> -Y, then rotation {of.rotation_axis} {of.rotation_deg:g} deg; distances do not depend on it",
         "Frame numbers are ProAnalyst numbers (first video frame = 0)."]
    for pt in pts:
        L += ["", "=" * 72, "POINT " + pt["name"], "=" * 72]
        if not len(pt["frames"]):
            L += ["  - " + w for w in pt["warnings"]]
            continue
        em = float(np.nanmedian(pt["epipolarPx"]))
        verdict = "OK, calibration consistent with these videos" if em <= epi_thr else "CALIBRATION DOES NOT MATCH THESE VIDEOS"
        L += ["", "1. STEREO MATCH (is the calibration valid for this rig?)",
              f"   epipolar median {em:.2f} px (flag {epi_thr:.2f})   reprojection median {np.nanmedian(pt['reprojectionPx']):.2f} px",
              "   -> " + verdict, "", f"2. REST PERIODS ({pt['detection']})"]
        if not pt["rest"]:
            L.append("   none found")
        for i, r in enumerate(pt["rest"]):
            L.append(f"   rest {i + 1}: frames {r['frames'][0]}-{r['frames'][-1]} ({len(r['frames'])} frames)   noise Cam1 "
                     f"{r['noise2D'][0]:.3f} px, Cam2 {r['noise2D'][1]:.3f} px, 3D {r['noise3D']:.4f} {units}")
        L += ["", "3. MOVES (distance between the mean positions of consecutive rest periods)"]
        if not pt["moves"]:
            L.append("   none (fewer than two rest periods)")
        for mv in pt["moves"]:
            L.append(f"   move {mv['fromRest']} (rest {mv['fromRest']} -> {mv['toRest']}): measured {mv['measured']:.4f} {units} "
                     f"(undistorted {mv['measuredUndist']:.4f})")
            if np.isfinite(mv["expected"]):
                L.append(f"      commanded {mv['expected']:.4f}, error {mv['error']:+.4f} {units} ({mv['errorPct']:+.2f} %), scale {mv['scale']:.5f}")
            d = mv["direction"]
            L.append(f"      direction [{d[0]:.3f} {d[1]:.3f} {d[2]:.3f}], {mv['angleToMove1_deg']:.2f} deg from move 1 (sign ignored)")
            L.append(f"      off-line during move: RMS {mv['straightRMS']:.4f}, max {mv['straightMax']:.4f} {units}")
            L.append(f"      halfway at frame {mv['halfwayFrameCam1']:.2f} (Cam1) / {mv['halfwayFrameCam2']:.2f} (Cam2), "
                     f"offset {mv['syncOffsetFrames']:+.2f} frames")
        if len(pt["moves"]) > 1 and all(np.isfinite(mv["expected"]) for mv in pt["moves"]):
            e = np.array([mv["error"] for mv in pt["moves"]])
            L.append(f"   all moves: mean error {e.mean():+.4f} {units}, RMS error {np.sqrt(np.mean(e ** 2)):.4f} {units}, "
                     f"mean scale {np.mean([mv['scale'] for mv in pt['moves']]):.5f}")
        L += ["", "WARNINGS"] + (["   none"] if not pt["warnings"] else ["   - " + w for w in pt["warnings"]])
    L += ["", "HOW TO READ THIS", "  1 must be OK before the distances in 3 mean anything.",
          "  Rest noise is the measurement floor; errors below a few times the 3D noise are not significant.",
          "  A sync offset over about half a frame means the videos do not start on the same frame.",
          "  Off-line distance much larger than the rest noise means a curved path: a stage problem or a bad calibration."]
    with open(os.path.join(out, "KnownMotion_Summary.txt"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(L) + "\n")
    return {"out_dir": out, "points": pts, "summary": L, "units": units}


def _figures(out, pts, units):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for pt in pts:
        if not len(pt["frames"]):
            continue
        fr, segs = pt["frames"], pt["segs"]
        ref = segs[0] if segs else np.flatnonzero(pt["valid"])[:1]
        fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
        for c in range(2):
            axs[0].plot(fr, np.linalg.norm(pt["px"][c] - pt["px"][c][ref].mean(0), axis=1), lw=0.9, label=f"Cam{c + 1}")
        axs[0].set_ylabel("2D displacement (px)"); axs[0].legend()
        P0 = pt["P"][ref].mean(0)
        axs[1].plot(fr, np.linalg.norm(pt["P"] - P0, axis=1), lw=0.9)
        axs[1].set_ylabel(f"3D displacement ({units})")
        for k, mv in enumerate(pt["moves"]):
            xm = (fr[segs[k][-1]] + fr[segs[k + 1][0]]) / 2
            txt = f"{mv['measured']:.3f}" + (f" ({mv['error']:+.3f})" if np.isfinite(mv["expected"]) else "")
            axs[1].text(xm, np.linalg.norm(pt["rest"][k + 1]["mean3D"] - P0), txt, ha="center", va="bottom", fontsize=8)
        axs[2].plot(fr, pt["P"] - P0, lw=0.9); axs[2].legend(["X", "Y", "Z"]); axs[2].set_ylabel(f"position change ({units})")
        axs[3].plot(fr, pt["speed"], lw=0.9)
        if not pt["isStatic"]:
            axs[3].axhline(pt["restThreshold"], ls="--", color="k", lw=0.8)
        axs[3].set_ylabel("speed (px/frame)"); axs[3].set_xlabel("Frame")
        for ax in axs:
            ax.grid(True, alpha=0.3)
            for idx in segs:
                ax.axvspan(fr[idx[0]], fr[idx[-1]], color=(0.3, 0.8, 0.3), alpha=0.15)
        fig.suptitle(f"{pt['name']}: known-motion check")
        fig.savefig(os.path.join(out, f"KnownMotion_{pt['name']}.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
