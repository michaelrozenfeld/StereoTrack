"""RunSummary.txt, as TM_Step2_RunAll's writeSummary, plus plain-language
diagnosis of warnings for the GUI."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

from .gapfill import nan_runs
from .tracker import FLAG_NAMES


def list_runs(r: np.ndarray, max_list: int = 20) -> str:
    """Runs as frame numbers (first video frame = 0), e.g. '120-124, 300'."""
    parts = [f"{a}" if a == b else f"{a}-{b}" for a, b in r[:max_list]]
    txt = ", ".join(parts)
    if len(r) > max_list:
        txt += f", ... ({len(r) - max_list} more)"
    return txt


def build_summary(R, software: str = "StereoTrack") -> list[str]:
    names = R.point_names
    P = R.params
    L = [f"{software} run summary, {_dt.datetime.now():%Y-%m-%d %H:%M:%S}", ""]
    for c in R.cams:
        L.append(f"Camera {c.camera} video  : {c.video_path}")
    if R.calibration:
        L.append("Calibration     : " + str(R.calibration.get("source", "")))
    if getattr(R, "scale", None):
        sc = R.scale_object()
        L.append(f"2D scale        : {sc.describe()} ({sc.source or 'embedded'})")
    if R.txt_dir:
        L.append(f"TXT export      : {P.get('exportTracks', 'Raw')} tracks -> {R.txt_dir}")
        L.append("                  (set this as mk04's input folder)")
    L.append(f"Run parameters  : max gap filled {P.get('maxGap', 5)}, epipolar flag {P.get('epiThresholdPx', 5):.2f} px, "
             f"reprojection flag {P.get('reprojThresholdPx', 2):.2f} px")
    for c in R.cams:
        q = c.config.get("params", {})
        if q:
            L.append(f"Camera {c.camera} tracking: search half-size {q.get('searchHalfPx'):g} px, min NCC {q.get('nccMin'):.2f}, "
                     f"min margin {q.get('marginMin'):.2f}, max coast {q.get('maxCoast')}, template update {q.get('updateMode')}, "
                     f"subpixel {q.get('subpixel')}, template padding {100 * q.get('templatePad', 0.5):.0f} %, "
                     f"scale step {100 * q.get('scaleStep', 0.02):.1f} %, recovery {q.get('recovery', 'rigid')}, "
                     f"template {q.get('templateShape', 'square')}"
                     + (f" with rotation search {q.get('rotationStep'):g}°" if q.get('rotationStep') else "") + ", "
                     + (f"ROBUST tracking on (group search up to {q.get('lostSearchMax', 6):g}x)" if q.get('robust')
                        else "robust tracking off (MATLAB behaviour)"))
    fr = P.get("frameRange")
    if fr:
        L.append(f"Frames analysed : {fr[0]}-{fr[1]}")
    L += ["Frame numbers below are ProAnalyst numbers (first video frame = 0).", "",
          "FRAMES: " + ", ".join(f"Camera {c.camera} {c.n_frames}" for c in R.cams), "",
          "TRACKING RATE (% of frames with a position, raw) AND TEMPLATE USED (% of tracked frames)"]
    for c in R.cams:
        for m, name in enumerate(names):
            s = c.templateSource[:, m]
            nt = max(int(np.count_nonzero(s)), 1)
            pk = c.peakNCC[:, m]
            med = np.nanmedian(pk) if np.isfinite(pk).any() else np.nan
            mn = np.nanmin(pk) if np.isfinite(pk).any() else np.nan
            analysed = c.flag[:, m] != 8
            rate = 100 * np.mean(s[analysed] > 0) if analysed.any() else 0.0
            L.append(f"  Cam{c.camera} {name:<12} {rate:6.2f} %   original {100 * np.sum(s == 1) / nt:5.1f} %, "
                     f"current {100 * np.sum(s == 2) / nt:5.1f} %   peak NCC median {med:.3f}, min {mn:.3f}")
    L += ["", "GAPS IN RAW TRACKS (NaN runs) AND FLAG COUNTS (frames)"]
    for c in R.cams:
        for m, name in enumerate(names):
            analysed = c.flag[:, m] != 8
            g = nan_runs(np.isnan(c.X[:, m]) & analysed)
            longest = int((g[:, 1] - g[:, 0] + 1).max()) if len(g) else 0
            ninterp = int(np.count_nonzero(c.interpolated[:, m])) if c.interpolated is not None else 0
            L.append(f"  Cam{c.camera} {name:<12} {len(g)} gaps (longest {longest}), interpolated in filled tracks {ninterp}")
            counts = np.bincount(c.flag[:, m].astype(int), minlength=len(FLAG_NAMES))
            L.append("      " + ", ".join(f"{FLAG_NAMES[i]} {counts[i]}" for i in range(1, 8)))
            if len(g):
                L.append("      gaps at: " + list_runs(g))
            re = nan_runs(c.flag[:, m] == 2)
            if len(re):
                L.append("      reacquired at: " + list_runs(re))
            co = nan_runs(c.flag[:, m] == 6)
            if len(co):
                L.append("      collisions at: " + list_runs(co))
    if R.stereo:
        L += ["", "STEREO CHECKS (frames where both cameras tracked the point)"]
        for m, name in enumerate(names):
            e = R.epipolarPx[:, m]
            q = R.reprojectionPx[:, m]
            if np.isfinite(e).any():
                L.append(f"  {name:<12} epipolar median {np.nanmedian(e):.2f} / max {np.nanmax(e):.2f} px "
                         f"({int(np.count_nonzero(R.epipolarFlag[:, m]))} frames > {P.get('epiThresholdPx', 5):.2f})   "
                         f"reprojection median {np.nanmedian(q):.2f} / max {np.nanmax(q):.2f} px "
                         f"({int(np.count_nonzero(R.reprojectionFlag[:, m]))} sustained frames > {P.get('reprojThresholdPx', 2):.2f})")
            else:
                L.append(f"  {name:<12} never tracked in both cameras on the same frame")
            fl = nan_runs(R.epipolarFlag[:, m] | R.reprojectionFlag[:, m])
            if len(fl):
                L.append("      flagged at: " + list_runs(fl))
    L += ["", "WARNINGS"]
    L += ["  none"] if not R.warnings else ["  - " + w for w in R.warnings]
    return L


def write_summary(path: str, R, software: str = "StereoTrack"):
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(build_summary(R, software)) + "\n")


@dataclass
class Advice:
    level: str        # 'ok' | 'info' | 'warning' | 'problem'
    title: str
    detail: str
    action: str = ""


def diagnose(R) -> list[Advice]:
    """Plain-language reading of a run (README sections 8 and 11)."""
    out: list[Advice] = []
    P = R.params
    for c in R.cams:
        analysed = c.flag != 8
        for m, name in enumerate(R.point_names):
            a = analysed[:, m]
            if not a.any():
                continue
            rate = 100 * np.mean(np.isfinite(c.X[a, m]))
            counts = np.bincount(c.flag[a, m].astype(int), minlength=len(FLAG_NAMES))
            if rate < 95:
                worst = int(np.argmax(counts[3:8])) + 3
                tip = {
                    3: "Look at those frames in Preview: the correlation surface shows why. If they look fine, lower Strictness slightly.",
                    4: "A neighbour is inside the search window. Lower the search area if the motion allows.",
                    5: ("The motion is faster than the window allows. Raise the search area (keep it below half the closest "
                        "distance between points)" + ("" if c.config.get("params", {}).get("robust") else
                                                      ", or turn on 'Robust tracking' in Preview & "
                                                      "tune: a jerk that snaps back otherwise sends the search away") + "."),
                    6: "Two points land on the same spot. Lower the search area or the max coast frames.",
                    7: "The point leaves the image. Nothing to tune; those frames stay empty.",
                }.get(worst, "")
                out.append(Advice("problem" if rate < 80 else "warning", f"Cam{c.camera} {name}: tracked in only {rate:.1f}% of frames",
                                  f"Most common reason: {FLAG_NAMES[worst]} ({counts[worst]} frames).", tip))
            elif counts[5] > 10:
                out.append(Advice("info", f"Cam{c.camera} {name}: {counts[5]} 'search edge' frames",
                                  "The point moved further than the search window allows on those frames.",
                                  "Raise the search area if no neighbour comes into the window."))
            if counts[4] > 10:
                out.append(Advice("info", f"Cam{c.camera} {name}: {counts[4]} 'ambiguous' frames",
                                  "A second, almost equally good match was inside the window (usually a neighbour).",
                                  "Check the correlation surface for a second peak; lower the search area."))
            src = c.templateSource[a, m]
            if np.count_nonzero(src) and np.mean(src[src > 0] == 2) > 0.2:
                out.append(Advice("info", f"Cam{c.camera} {name}: the current template gave {100 * np.mean(src[src > 0] == 2):.0f}% of positions",
                                  "The original template no longer fits well (rotation, lighting, focus or overlap).",
                                  "Check the peak NCC plot; consider re-placing the point on a later frame."))
    if R.stereo:
        thr = P.get("epiThresholdPx", 5)
        for m, name in enumerate(R.point_names):
            e = R.epipolarPx[:, m]
            if not np.isfinite(e).any():
                continue
            med, sd = float(np.nanmedian(e)), float(np.nanstd(e))
            if med > thr:
                if med > 20 and sd < 0.25 * med:
                    out.append(Advice("problem", f"{name}: epipolar distance {med:.1f} px on every frame",
                                      "A large, nearly constant error points to the calibration, not the tracking: the cameras "
                                      "have moved, refocused or been remounted since calibrating, or the videos belong to another rig.",
                                      "Recalibrate for this setup. Displacements may still be close; absolute 3D positions are not trustworthy."))
                else:
                    out.append(Advice("warning", f"{name}: median epipolar distance {med:.2f} px (> {thr:g} px)",
                                      "The two cameras may be tracking slightly different spots on the marker, or the point order differs.",
                                      "Re-place this point in Camera 2 with the epipolar line shown and accept 'Move onto line'."))
            elif np.count_nonzero(R.epipolarFlag[:, m]) > 0.05 * np.isfinite(e).sum():
                out.append(Advice("info", f"{name}: epipolar distance high on some frames",
                                  "One camera may be on a wrong spot on those frames, or the cameras are not in sync during fast motion.",
                                  "Review those frames in the Review tab."))
    if not out:
        out.append(Advice("ok", "No problems found", "Every point was tracked in at least 95% of frames"
                          + (" and the stereo checks agree." if R.stereo else ".")))
    return out
