"""ProAnalyst 2D TXT export format, read and written exactly as the MATLAB
code does (header, CRLF line endings, column widths), so mk04 and other lab
scripts read the files unchanged."""
from __future__ import annotations

import datetime as _dt
import math
import os
import re
from dataclasses import dataclass

import numpy as np

CAMERA_TOKENS = {
    1: ("cam1", "camera1", "cam_1", "camera_1"),
    2: ("cam2", "camera2", "cam_2", "camera_2"),
}
ALL_CAMERA_TOKENS = CAMERA_TOKENS[1] + CAMERA_TOKENS[2]


def _e(v: float) -> str:
    """MATLAB fprintf %e (NaN prints as NaN, Inf as Inf)."""
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return "%e" % v


def write_txt(path: str, video_path: str, rate_hz: float, name: str, x, y, stamp: _dt.datetime | None = None):
    """One point of one camera. Missing samples are written as NaN, which mk04
    drops per camera before pairing frames. Frame 0 is the first video frame;
    time = frame / record rate, rounded to 1e-7 s as ProAnalyst does."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    stamp = stamp or _dt.datetime.now()
    lines = [
        "# Date         : " + stamp.strftime("%Y-%m-%d"),
        "# Time         : " + stamp.strftime("%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}000",
        "# File Name    : " + str(video_path),
        "# Record Rate  : %f" % rate_hz,
        "#",
        "# Calibration 1 : Name: Calibration1, Type: Normal, Scale: 1 pixels/<none>,        1 <none>/pixel,  "
        "Origin: 0.0, 0.0 pixels, Tilt: 0 degrees, System: Left-Handed Coordinate, Calibration Units: <none>",
        "# Export Units : Pixels",
        "#",
        "#",
        "#   Frame   Time           %-31s" % name,
        "#                           x               y             ",
    ]
    out = []
    for k in range(x.size):
        t = round(k / rate_hz, 7)
        out.append("%9d,  %s,  %s,  %s" % (k, _e(t), _e(x[k]), _e(y[k])))
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join(lines + out) + "\r\n")


@dataclass
class TxtTrack:
    path: str
    frame: np.ndarray
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    rate_hz: float
    video: str
    feature: str

    def on_grid(self, frames: np.ndarray) -> np.ndarray:
        """[x y] on the given frame numbers (NaN where the file has no row)."""
        out = np.full((len(frames), 2), np.nan)
        lookup = {int(f): i for i, f in enumerate(self.frame)}
        for j, f in enumerate(frames):
            i = lookup.get(int(f))
            if i is not None:
                out[j] = (self.x[i], self.y[i])
        return out


def read_txt(path: str) -> TxtTrack:
    """Frame, time, x, y of the first feature in a ProAnalyst TXT export.
    Rows whose frame is not a number are skipped; NaN positions are kept."""
    rate, video, feature = math.nan, "", ""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if "record rate" in line.lower():
                    m = re.search(r"Record\s*Rate\s*:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)", line, re.I)
                    if m:
                        v = float(m.group(1))
                        if v > 0:
                            rate = v
                elif line.lower().startswith("# file name"):
                    video = line.split(":", 1)[1].strip()
                elif re.search(r"\bframe\b", line, re.I) and re.search(r"\btime\b", line, re.I) and not feature:
                    c = re.sub(r"\bFrame\b|\bTime\b", "", line.replace("#", ""), flags=re.I)
                    feature = re.sub(r"\s+", " ", c).strip()
                continue
            if "," not in line or not re.match(r"^[+-]?\d", line):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            vals = []
            for p in parts[:4]:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals.append(math.nan)
            rows.append(vals)
    a = np.array(rows, float).reshape(-1, 4)
    keep = np.isfinite(a[:, 0]) & (a[:, 0] >= 0)
    a = a[keep]
    return TxtTrack(path=path, frame=a[:, 0].astype(int), time=a[:, 1], x=a[:, 2], y=a[:, 3],
                    rate_hz=rate, video=video, feature=feature)


def camera_from_filename(name: str) -> int | None:
    low = os.path.basename(name).lower()
    is1 = any(t in low for t in CAMERA_TOKENS[1])
    is2 = any(t in low for t in CAMERA_TOKENS[2])
    if is1 == is2:
        return None
    return 1 if is1 else 2


def feature_from_filename(name: str, cam: int) -> str:
    """mk04's extractFeatureNameFromFilename: text after the camera token, or
    the stem with the token removed."""
    stem = os.path.splitext(os.path.basename(name))[0]
    low = stem.lower()
    for tok in CAMERA_TOKENS[cam]:
        i = low.find(tok)
        if i >= 0:
            cand = re.sub(r"^[_\-\s]+", "", stem[i + len(tok):]).strip()
            if cand:
                return cand
    s = stem
    for tok in CAMERA_TOKENS[cam]:
        s = re.sub(re.escape(tok), "", s, flags=re.I)
    s = re.sub(r"[_\-\s]+", "_", s).strip("_").strip()
    return s
