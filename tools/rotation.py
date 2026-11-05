"""Rotation jitter study: markers on a part that rotates up to ±14°, tracked
with the square template (MATLAB) and alternatives, scored on accuracy and
on jitter (frame-to-frame change of the error, which a smooth motion should
not have).

    python tools/rotation.py            # all marker kinds and settings
    python tools/rotation.py -k dot     # marker kinds whose name contains 'dot'

Marker kinds (the part's surface is textured and rotates with the markers):
    plain       ideal dark disc: rotation changes only the background in the template
    dot         disc with an off-centre light dot (a printed or worn mark) turning with it
    rough       disc with an uneven, wavy edge
    highlight   disc with a fixed specular highlight (does not turn: the light does not move)
    edge        a high-contrast straight edge (part boundary, printed line) 0.75 D from each marker, noise 4
    clutter     strongly textured surface (amplitude 45), noise 4

Results (±14°, 24 px markers; error = drift from the start offset, px; jitter = RMS frame-to-frame error change):

    marker   setting                     rms    max   jitter  lowest NCC
    plain    square (MATLAB)            0.053  0.113  0.048   0.94      every setting within 0.01 px
    edge     square (MATLAB)            0.175  0.475  0.105   0.76
    edge     circle, padding 0.5        0.129  0.306  0.104   0.86
    edge     circle, padding 0.25       0.082  0.203  0.071   0.95      best
    edge     circle + rotation 4°       0.154  0.394  0.162   0.96      steps between angles add jitter
    clutter  square (MATLAB)            0.137  0.368  0.082   0.77
    clutter  circle, padding 0.25       0.120  0.316  0.091   0.89
    clutter  circle + rotation 2°       0.083  0.211  0.079   0.98      best

The error under rotation is mostly a smooth bias that grows with the angle (the square's corners, which turn
the most, pull the match), not frame-to-frame noise. At ±25° (-a 25) the original template's NCC crosses
nccMin = 0.7 on 'clutter' and MATLAB's Anchored mode flips between the original and the current template
(10 switches, 0.71 px); robust mode does not flip.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stereotrack.core.discfit import fit_disc  # noqa: E402
from stereotrack.core.tracker import CameraConfig, TrackParams, initial_state, make_templates, track_frame  # noqa: E402

H, W, D = 240, 320, 24.0
N = 150
CENTRE = np.array([160.0, 120.0])
LAYOUT = np.array([[-45.0, -20.0], [40.0, -30.0], [5.0, 40.0]])     # marker offsets from the rotation centre
SS = 4                                                                # supersampling


AMP = 14.0


def angle(k):          # degrees: 0 -> +AMP -> -AMP -> 0, smooth
    return AMP * math.sin(2 * math.pi * k / N)


def _surface(kind: str):
    """Supersampled part image in its own coordinates (unrotated), and the marker centres."""
    rng = np.random.default_rng(5)
    hs, ws = H * SS, W * SS
    t = rng.normal(0, 1, (hs // 4 + 8, ws // 4 + 8))
    t = cv2.resize(cv2.GaussianBlur(t, (0, 0), 2.5), (ws + 32, hs + 32), interpolation=cv2.INTER_CUBIC)[16:-16, 16:-16]
    img = 185 + (45 if kind == "clutter" else 18) * t / t.std()
    ys, xs = (np.mgrid[0:hs, 0:ws] + 0.5) / SS + 0.5                       # MATLAB pixel coordinates
    for c in CENTRE + LAYOUT:
        u, v = xs - c[0], ys - c[1]
        r = np.hypot(u, v)
        th = np.arctan2(v, u)
        R = D / 2 * (1 + (0.06 * np.sin(5 * th) + 0.04 * np.sin(3 * th + 1) if kind == "rough" else 0))
        cov = np.clip((R - r) * SS + 0.5, 0, 1)
        img = img * (1 - cov) + 35 * cov
        if kind == "edge":
            band = np.clip((np.abs(v - 0.75 * D) - 1.5) * SS + 0.5, 0, 1)      # a 3 px dark line under the marker
            near = np.abs(u) < 2.5 * D
            img = np.where(near, img * band + 60 * (1 - band), img)
        if kind == "dot":
            cov = np.clip((0.12 * D - np.hypot(u - 0.22 * D, v + 0.1 * D)) * SS + 0.5, 0, 1)
            img = img * (1 - cov) + 120 * cov
    return img


def frames(kind: str):
    base = _surface(kind)
    rng = np.random.default_rng(1)
    cs = (CENTRE - 0.5) * SS            # rotation centre in supersampled array coordinates (pixel centres at i + 0.5)
    for k in range(N):
        a = angle(k)
        M = cv2.getRotationMatrix2D((float(cs[0]), float(cs[1])), -a, 1.0)   # +a = clockwise on screen (y down)
        img = cv2.warpAffine(base, M, (W * SS, H * SS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if kind == "highlight":
            ys, xs = (np.mgrid[0:H * SS, 0:W * SS] + 0.5) / SS + 0.5
            for p in truth(k):
                cov = np.clip((0.15 * D - np.hypot(xs - p[0] + 0.25 * D, ys - p[1] + 0.25 * D)) * SS + 0.5, 0, 1)
                img = img + 150 * cov
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        g = np.clip(np.round(img + rng.normal(0, 4.0 if kind in ("edge", "clutter") else 1.5, img.shape)), 0, 255).astype(np.uint8)
        yield np.repeat(g[:, :, None], 3, axis=2)


def truth(k):
    a = math.radians(angle(k))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return CENTRE + LAYOUT @ R.T


def run(kind, params: TrackParams):
    fr = list(frames(kind))
    xy0 = np.array([fit_disc(fr[0], p + 0.4, D)[0] for p in truth(0)])
    M = len(LAYOUT)
    cfg = CameraConfig(camera=1, point_names=[f"p{i}" for i in range(M)], point_type=["marker"] * M, size_px=np.full(M, D),
                       feature_template_px=np.full(M, np.nan), initial_xy=xy0, params=params)
    make_templates(cfg, fr[0])
    st = initial_state(cfg)
    out = np.full((N, M, 2), np.nan)
    src = np.zeros((N, M), int)
    peak = np.full((N, M), np.nan)
    for k in range(N):
        st, o = track_frame(st, fr[k], k + 1, cfg)
        out[k], src[k], peak[k] = o.xy, o.src, o.peak
    T = np.array([truth(k) for k in range(N)])
    e = out - T
    e -= e[0]                                         # the start offset (disc fit vs truth) is common to every method
    err = np.linalg.norm(e, axis=2)
    jit = np.linalg.norm(np.diff(e, axis=0), axis=2)  # frame-to-frame change of the error
    big = np.abs([angle(k) for k in range(N)]) > AMP / 2
    return dict(tracked=100 * np.isfinite(err).mean(), rms=float(np.sqrt(np.nanmean(err ** 2))), max=float(np.nanmax(err)),
                jitter=float(np.sqrt(np.nanmean(jit ** 2))), jitter_rot=float(np.sqrt(np.nanmean(jit[big[1:]] ** 2))),
                switches=int(np.count_nonzero(np.diff(src, axis=0))), ncc_rot=float(np.nanmin(peak)))


SETTINGS = {
    "square (MATLAB)": TrackParams(searchHalfPx=10),
    "square robust": TrackParams(searchHalfPx=10, robust=True),
    "circle": TrackParams(searchHalfPx=10, templateShape="circle"),
    "circle robust": TrackParams(searchHalfPx=10, templateShape="circle", robust=True),
    "square pad 0.25": TrackParams(searchHalfPx=10, templatePad=0.25),
    "circle pad 0.25": TrackParams(searchHalfPx=10, templateShape="circle", templatePad=0.25),
    "circle pad 0.25 robust": TrackParams(searchHalfPx=10, templateShape="circle", templatePad=0.25, robust=True),
    "circle + rotation 4°": TrackParams(searchHalfPx=10, templateShape="circle", rotationStep=4.0),
    "circle + rotation 2°": TrackParams(searchHalfPx=10, templateShape="circle", rotationStep=2.0),
    "circle + rotation 1°": TrackParams(searchHalfPx=10, templateShape="circle", rotationStep=1.0),
}
KINDS = ["plain", "dot", "rough", "highlight", "edge", "clutter"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="")
    ap.add_argument("-s", default="")
    ap.add_argument("-a", type=float, default=14.0, help="largest rotation, degrees")
    a = ap.parse_args(argv)
    global AMP
    AMP = a.a
    print(f"{'marker':10s} {'setting':20s} {'tracked':>8s} {'rms px':>7s} {'max px':>7s} {'jitter':>7s} {'jit rot':>7s} "
          f"{'src sw':>6s} {'min NCC':>8s}")
    for kind in KINDS:
        if a.k not in kind:
            continue
        for name, p in SETTINGS.items():
            if a.s not in name:
                continue
            r = run(kind, dataclasses.replace(p))
            print(f"{kind:10s} {name:20s} {r['tracked']:7.1f}% {r['rms']:7.3f} {r['max']:7.3f} {r['jitter']:7.3f} "
                  f"{r['jitter_rot']:7.3f} {r['switches']:6d} {r['ncc_rot']:8.3f}", flush=True)


if __name__ == "__main__":
    main()
