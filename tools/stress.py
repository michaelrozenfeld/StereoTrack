"""Tracking stress test: synthetic videos that push one difficulty at a time
(speed, jerks, rotation, blur, noise, scale, occlusion, clutter, compression…)
and score the tracker on each.

    python tools/stress.py                 # all scenarios, MATLAB and robust settings
    python tools/stress.py -k blur -v      # scenarios whose name contains 'blur', per-frame detail

Scores per scenario and setting:
    tracked   frames with a position, % of the frames where the marker is visible
    wrong     positions more than half a diameter from the truth (identity swaps,
              locks onto a neighbour or the background): the worst failure
    rms/max   error of the correct positions, px
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stereotrack.core.discfit import fit_disc  # noqa: E402
from stereotrack.core.tracker import (CameraConfig, TrackParams, initial_state, make_templates,  # noqa: E402
                                      track_frame)

H, W = 240, 320


# ----------------------------------------------------------------------------- rendering
@dataclasses.dataclass
class Marker:
    x: float
    y: float
    d: float
    aspect: float = 1.0      # minor/major axis (tilted marker)
    angle: float = 0.0       # degrees, major axis direction
    fg: float = 30.0         # marker grey level
    visible: bool = True
    highlight: float = 0.0   # specular spot strength (grey levels added)


def _coverage(xs, ys, m: Marker):
    """Antialiased ellipse coverage from the signed distance to the edge."""
    c, s = math.cos(math.radians(m.angle)), math.sin(math.radians(m.angle))
    u = (xs - m.x) * c + (ys - m.y) * s
    v = (-(xs - m.x) * s + (ys - m.y) * c) / max(m.aspect, 1e-3)
    r = np.sqrt(u * u + v * v)
    return np.clip(m.d / 2 - r + 0.5, 0, 1)


_TEXTURES: dict[int, np.ndarray] = {}


def texture(seed: int, amp: float, size=(H, W)) -> np.ndarray:
    key = (seed, size)
    if key not in _TEXTURES:
        rng = np.random.default_rng(seed)
        t = rng.normal(0, 1, (size[0] + 80, size[1] + 80))
        t = cv2.GaussianBlur(t, (0, 0), 3) + 0.4 * cv2.GaussianBlur(t, (0, 0), 1)
        _TEXTURES[key] = t / t.std()
    return amp * _TEXTURES[key]


@dataclasses.dataclass
class Look:
    bg: float = 200.0
    noise: float = 1.0
    blur: float = 0.0              # Gaussian sigma, px (defocus)
    motion_blur: float = 0.0       # fraction of the frame's motion smeared (1 = exposure = frame interval)
    gain: float = 1.0
    offset: float = 0.0
    texture: float = 0.0           # background texture amplitude, grey levels
    texture_shift: tuple = (0.0, 0.0)   # background moves with the scene (camera shake)
    gradient: float = 0.0          # left-right illumination gradient, grey levels
    jpeg: int = 0                  # JPEG quality (0 = off)
    occluders: list = dataclasses.field(default_factory=list)   # (x0, y0, x1, y1, grey)


def render(markers: list[Marker], look: Look, vel=None, seed=0) -> np.ndarray:
    ys, xs = np.mgrid[0:H, 0:W].astype(float) + 1.0       # MATLAB pixel centres
    img = np.full((H, W), look.bg)
    if look.texture:
        t = texture(7, look.texture)
        ox, oy = look.texture_shift
        ix, iy = int(round(40 - ox)), int(round(40 - oy))
        img = img + t[iy:iy + H, ix:ix + W]
    if look.gradient:
        img = img + look.gradient * (xs / W - 0.5)
    for k, m in enumerate(markers):
        if not m.visible:
            continue
        if look.motion_blur and vel is not None and np.isfinite(vel[k]).all() and np.hypot(*vel[k]) > 0.3:
            n = max(2, int(np.ceil(np.hypot(*vel[k]) * look.motion_blur * 2)))
            cov = np.zeros((H, W))
            for f in np.linspace(-0.5, 0.5, n):
                mm = dataclasses.replace(m, x=m.x + f * vel[k][0] * look.motion_blur,
                                         y=m.y + f * vel[k][1] * look.motion_blur)
                cov += _coverage(xs, ys, mm)
            cov /= n
        else:
            cov = _coverage(xs, ys, m)
        img = img * (1 - cov) + m.fg * cov
        if m.highlight:
            hl = Marker(m.x - 0.15 * m.d, m.y - 0.15 * m.d, 0.3 * m.d)
            img = img + m.highlight * _coverage(xs, ys, hl)
    for (x0, y0, x1, y1, g) in look.occluders:
        img[int(y0):int(y1), int(x0):int(x1)] = g
    if look.blur:
        img = cv2.GaussianBlur(img, (0, 0), look.blur)
    img = img * look.gain + look.offset
    rng = np.random.default_rng(seed)
    img = np.clip(np.round(img + rng.normal(0, look.noise, img.shape)), 0, 255).astype(np.uint8)
    if look.jpeg:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, look.jpeg])
        img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return np.repeat(img[:, :, None], 3, axis=2)


# ----------------------------------------------------------------------------- scenarios
@dataclasses.dataclass
class Scenario:
    name: str
    what: str
    frames: list            # per frame: list[Marker]
    looks: list             # per frame: Look
    d: float                # diameter the user would enter


def _pts(path, d, **kw):
    return [[Marker(p[0], p[1], d, **kw) for p in fr] for fr in path]


def _scn(name, what, path, d, look=None, looks=None, **kw):
    frames = _pts(path, d, **kw)
    return Scenario(name, what, frames, looks or [look or Look()] * len(frames), d)


def triangle(c, r, a):
    return np.array([[c[0] + r * math.cos(a + k * 2 * math.pi / 3), c[1] + r * math.sin(a + k * 2 * math.pi / 3)]
                     for k in range(3)])


def scenarios() -> list[Scenario]:
    S = []
    n = 120
    t = np.arange(n, dtype=float)
    D = 20.0
    tri = lambda c, a=0.0: triangle(c, 34, a)  # noqa: E731

    # speed sweep: constant velocity, rigid triangle
    for v in (4, 8, 12, 16):
        x = 60 + np.abs(((v * t) % 400) - 200)
        path = np.array([tri((xx, 120)) for xx in x])
        S.append(_scn(f"speed_{v}px", f"constant {v} px/frame, bouncing off the frame edges", path, D))
    # oscillation: sinusoid with sharp reversals
    for amp, per in ((40, 12), (60, 8)):
        x = 160 + amp * np.sin(2 * np.pi * t / per)
        S.append(_scn(f"oscillate_a{amp}_T{per}", f"sinusoid ±{amp} px, period {per} frames", np.array([tri((xx, 120)) for xx in x]), D))
    # jerks: one-frame jerk and rebound, every 15 frames
    pos = [np.array([120.0, 120.0])]
    for k in range(1, n):
        st = np.array([0.5, 0.2])
        if k % 15 == 0:
            st = np.array([18.0, -4.0])
        elif k % 15 == 1:
            st = np.array([-14.0, 3.0])
        pos.append(pos[-1] + st)
    S.append(_scn("jerk_rebound", "18 px jerk and 14 px rebound every 15 frames", np.array([tri(p) for p in pos]), D))
    # dropped frames: steady motion, every 10th frame jumps 4 frames of motion
    x, xs = 80.0, []
    for k in range(n):
        x += 2.5 * (4 if k % 10 == 0 and k else 1)
        xs.append(x if x < 260 else 520 - x)
    S.append(_scn("dropped_frames", "2.5 px/frame with every 10th frame skipping 3 frames", np.array([tri((xx, 120)) for xx in xs]), D))
    # rotation of the rigid body
    for w in (3, 8):
        S.append(_scn(f"rotate_{w}deg", f"triangle rotating {w}°/frame about its centre",
                      np.array([tri((160, 120), math.radians(w * k)) for k in range(n)]), D))
    # random vibration
    rng = np.random.default_rng(3)
    jit = np.cumsum(rng.normal(0, 3, (n, 2)), axis=0) * 0.5 + rng.normal(0, 4, (n, 2))
    S.append(_scn("vibration", "random walk plus ±4 px white jitter per frame",
                  np.array([tri((160 + j[0], 120 + j[1])) for j in jit]), D))
    # appearance
    slow = np.array([tri((100 + 1.0 * k, 120 + 0.3 * k)) for k in range(n)])
    for nz in (8, 20):
        S.append(_scn(f"noise_{nz}", f"sensor noise σ = {nz} grey levels", slow, D, Look(noise=nz)))
    S.append(_scn("low_contrast", "marker only 25 grey levels darker than the background, noise 4",
                  slow, D, Look(noise=4), fg=175))
    S.append(_scn("flicker", "brightness flickers ±30 % frame to frame",
                  slow, D, looks=[Look(gain=1 + 0.3 * math.sin(k * 2.1)) for k in range(n)]))
    S.append(_scn("exposure_ramp", "exposure falls to 35 % then recovers (gain and offset)", slow, D,
                  looks=[Look(gain=1 - 0.65 * math.sin(math.pi * k / n), offset=10 * math.sin(math.pi * k / n)) for k in range(n)]))
    S.append(_scn("defocus", "focus drifts: blur σ 0 → 4 px → 0", slow, D,
                  looks=[Look(blur=4 * math.sin(math.pi * k / n)) for k in range(n)]))
    v6 = 60 + np.abs(((6 * t) % 400) - 200)
    S.append(_scn("motion_blur", "6 px/frame with full-exposure motion blur", np.array([tri((xx, 120)) for xx in v6]), D,
                  Look(motion_blur=1.0)))
    S.append(_scn("jpeg_q15", "heavy compression (JPEG quality 15), noise 3", slow, D, Look(noise=3, jpeg=15)))
    S.append(_scn("gradient_shadow", "a shadow edge sweeps across the scene", slow, D,
                  looks=[Look(gradient=-160 * math.sin(math.pi * k / n)) for k in range(n)]))
    hl = _scn("highlight", "a specular highlight comes and goes on the markers", slow, D)
    hl.frames = [[dataclasses.replace(m, highlight=150 * (k % 40 > 20)) for m in fr] for k, fr in enumerate(hl.frames)]
    S.append(hl)
    # scale
    sc = 1 + 0.6 * np.sin(np.pi * t / n)
    fr = [[Marker(p[0], p[1], D * sc[k]) for p in triangle((160, 120), 34 * sc[k], 0)] for k in range(n)]
    S.append(Scenario("zoom_in", "zoom to 1.6× and back (markers and spacing grow)", fr, [Look()] * n, D))
    sc = 1 - 0.45 * np.sin(np.pi * t / n)
    fr = [[Marker(p[0], p[1], D * sc[k]) for p in triangle((160, 120), 34 * sc[k], 0)] for k in range(n)]
    S.append(Scenario("zoom_out", "zoom to 0.55× and back", fr, [Look()] * n, D))
    # tilt: markers become ellipses
    asp = 1 - 0.6 * np.sin(np.pi * t / n)
    fr = [[Marker(p[0], p[1], D, aspect=asp[k], angle=20) for p in slow[k]] for k in range(n)]
    S.append(Scenario("tilt", "part tilts: markers flatten to 0.4 aspect ratio and back", fr, [Look()] * n, D))
    # occlusion
    for L in (5, 20):
        fr = _pts(slow, D)
        for k in range(40, 40 + L):
            fr[k][0].visible = False
        S.append(Scenario(f"occlude_one_{L}", f"one marker hidden for {L} frames while the body moves",
                          fr, [Look()] * n, D))
    fast = np.array([tri((60 + 1.6 * k, 120 + 0.4 * k)) for k in range(n)])
    fr = _pts(fast, D)
    for k in range(50, 70):
        for m in fr[k]:
            m.visible = False
    S.append(Scenario("occlude_all_20", "every marker hidden for 20 frames (arm passes in front), body keeps moving",
                      fr, [Look()] * n, D))
    occ = [Look(occluders=[(150, 0, 175, H, 120)]) for _ in range(n)]
    S.append(_scn("occluder_bar", "a vertical bar the markers pass behind (partial, then full)",
                  np.array([tri((80 + 1.5 * k, 120)) for k in range(n)]), D, looks=occ))
    # half-covered marker
    fr = _pts(slow, D)
    occ = [Look(occluders=[(fr[k][0].x, fr[k][0].y - 12, fr[k][0].x + 12, fr[k][0].y + 12, 200)] if 40 <= k < 70 else [])
           for k in range(n)]
    S.append(Scenario("half_covered", "one marker half covered for 30 frames", fr, occ, D))
    # clutter
    S.append(_scn("textured_bg", "strongly textured background (amplitude 35)", slow, D, Look(texture=35)))
    S.append(_scn("camera_shake", "textured background, the whole image shakes ±6 px", slow, D,
                  looks=[Look(texture=30, texture_shift=(6 * math.sin(k * 1.7), 6 * math.cos(k * 2.3))) for k in range(n)]))
    for d_gap in (1.2, 1.6):
        a = np.stack([60 + 2.0 * t, np.full(n, 120.0)], axis=1)
        b = np.stack([260 - 2.0 * t, np.full(n, 120.0 + d_gap * D)], axis=1)
        S.append(_scn(f"pass_by_{d_gap}D", f"two markers pass each other {d_gap} diameters apart",
                      np.stack([a, b], axis=1), D))
    a = np.stack([60 + 2.0 * t, 120 + 0 * t], axis=1)
    b = np.stack([60 + 2.0 * t, 120 + 40 * np.cos(np.pi * t / 60)], axis=1)
    S.append(_scn("cross_paths", "two markers cross (identical appearance, cross at frame 30 and 90)",
                  np.stack([a, b], axis=1), D))
    # distractor: an untracked look-alike marker passes close
    fr = _pts(slow, D)
    for k in range(n):
        fr[k].append(Marker(300 - 2.0 * k, fr[k][0].y + 1.3 * D, D))
    sc = Scenario("distractor", "an untracked identical marker passes 1.3 D from a tracked one", fr, [Look()] * n, D)
    sc.tracked = 3
    S.append(sc)
    # leaves the frame
    x = np.concatenate([np.linspace(160, 330, 50), np.linspace(330, 160, 70)])
    S.append(_scn("leave_frame", "a marker leaves the image for ~20 frames and comes back",
                  np.stack([np.stack([x, np.full(n, 120.0)], axis=1)], axis=1), D))
    # small markers
    S.append(_scn("tiny_markers", "6 px markers moving 2 px/frame", np.array([triangle((100 + 2 * k * 0.6, 120), 20, 0) for k in range(n)]),
                  6.0))
    # dense cluster
    xb = 30 + np.abs(((4 * t) % 320) - 160)
    S.append(_scn("dense", "five markers 1.15 D apart moving together at 4 px/frame, bouncing",
                  np.array([[(xx + 23 * j, 120.0) for j in range(5)] for xx in xb]), D))
    S.append(_scn("blackout", "the image goes black for 8 frames (lights off / dropped exposure)", slow, D,
                  looks=[Look(gain=0.0, offset=0, noise=0) if 50 <= k < 58 else Look() for k in range(n)]))
    S.append(_scn("saturated", "the image saturates white for 8 frames", slow, D,
                  looks=[Look(gain=3.0, offset=100) if 50 <= k < 58 else Look() for k in range(n)]))
    xe = 24 - 16 * np.sin(np.pi * t / n)
    S.append(_scn("edge_drift", "markers drift to the image edge (half outside) and back",
                  np.array([[(xx, 60.0), (xx, 120.0), (xx + 40, 90.0)] for xx in xe]), D))
    return S


# ----------------------------------------------------------------------------- running
def run(sc: Scenario, params: TrackParams, verbose=False):
    n_tracked = getattr(sc, "tracked", len(sc.frames[0]))
    truth = np.array([[[m.x, m.y] for m in fr[:n_tracked]] for fr in sc.frames])
    def seen(m, lk):
        r = m.d / 2      # the whole marker must be in the image
        if not m.visible or lk.gain == 0 or not (0.5 + r <= m.x <= W + 0.5 - r and 0.5 + r <= m.y <= H + 0.5 - r):
            return False
        return not any(x0 <= m.x <= x1 and y0 <= m.y <= y1 for (x0, y0, x1, y1, _) in lk.occluders)
    vis = np.array([[seen(m, lk) for m in fr[:n_tracked]] for fr, lk in zip(sc.frames, sc.looks)])
    vel = np.vstack([np.zeros((1,) + truth.shape[1:]), np.diff(truth, axis=0)])
    allpos = [np.array([[m.x, m.y] for m in fr]) for fr in sc.frames]
    allvel = [np.zeros_like(allpos[0])] + [allpos[k] - allpos[k - 1] for k in range(1, len(allpos))]
    frame0 = render(sc.frames[0], sc.looks[0], allvel[0], seed=0)
    xy0 = np.array([fit_disc(frame0, p + 0.6, sc.d)[0] for p in truth[0]])
    M = n_tracked
    p = dataclasses.replace(params, searchHalfPx=max(5.0, round(0.4 * sc.d)) if params.searchHalfPx <= 0 else params.searchHalfPx)
    cfg = CameraConfig(camera=1, point_names=[f"p{i}" for i in range(M)], point_type=["marker"] * M,
                       size_px=np.full(M, float(sc.d)), feature_template_px=np.full(M, np.nan), initial_xy=xy0, params=p)
    if not make_templates(cfg, frame0):
        raise RuntimeError("template outside the frame")
    st = initial_state(cfg)
    n = len(sc.frames)
    out = np.full((n, M, 2), np.nan)
    flags = np.zeros((n, M), int)
    for k in range(n):
        fr = frame0 if k == 0 else render(sc.frames[k], sc.looks[k], allvel[k], seed=k)
        st, o = track_frame(st, fr, k + 1, cfg)
        out[k], flags[k] = o.xy, o.flag
    err = np.linalg.norm(out - truth, axis=2)
    found = np.isfinite(err)
    D = np.array([[m.d for m in fr[:n_tracked]] for fr in sc.frames])
    wrong = found & (err > 0.5 * D)
    right = found & ~wrong
    res = dict(
        tracked=100 * np.count_nonzero(found & vis) / max(np.count_nonzero(vis), 1),
        wrong=int(np.count_nonzero(wrong)),
        ghost=int(np.count_nonzero(found & ~vis)),       # a position while the marker is not visible
        rms=float(np.sqrt(np.mean(err[right] ** 2))) if right.any() else math.nan,
        max=float(err[right].max()) if right.any() else math.nan,
        first_wrong=int(np.argmax(wrong.any(axis=1))) if wrong.any() else -1,
        first_lost=int(np.argmax((~found & vis).any(axis=1))) if (~found & vis).any() else -1,
    )
    if verbose:
        for k in range(n):
            if (~found[k] & vis[k]).any() or wrong[k].any() or k == res["first_lost"]:
                print(f"    frame {k:3d}  flags {flags[k].tolist()}  err {np.round(err[k], 2).tolist()}")
    return res


SETTINGS = {
    "matlab": TrackParams(searchHalfPx=0),             # 0 = the app's default (0.4 x diameter)
    "robust": TrackParams(searchHalfPx=0, robust=True),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", default="", help="only scenarios whose name contains this")
    ap.add_argument("-v", action="store_true", help="print failing frames")
    ap.add_argument("-s", default=",".join(SETTINGS), help="settings to run (comma separated)")
    a = ap.parse_args(argv)
    names = a.s.split(",")
    print(f"{'scenario':22s}" + "".join(f"{n:>34s}" for n in names))
    print(f"{'':22s}" + "".join(f"{'tracked  wrong ghost   rms   max':>34s}" for _ in names))
    rows = []
    for sc in scenarios():
        if a.k not in sc.name:
            continue
        t0 = time.time()
        line = f"{sc.name:22s}"
        res = {}
        for n in names:
            r = run(sc, SETTINGS[n], a.v)
            res[n] = r
            bad = r["wrong"] > 0 or r["tracked"] < 95
            line += f"{'!' if bad else ' ':>4s}{r['tracked']:6.1f}% {r['wrong']:6d} {r['ghost']:5d} {r['rms']:5.2f} {r['max']:5.2f}"
        print(line + f"   ({time.time() - t0:.0f} s)  {sc.what}", flush=True)
        rows.append((sc.name, res))
    return rows


if __name__ == "__main__":
    main()
