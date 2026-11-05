"""Template-matching tracker: a line-by-line translation of the MATLAB
functions initialState / trackFrame / matchPoint / failureCode / makeTemplates
shared by TM_Step1_Setup.m and TM_Step2_RunAll.m.

Identity comes from the motion prediction and the restricted search window,
never from appearance, since all markers look alike.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import numpy as np

from .ncc import Match, crop_to_frame, cut_template, match_template, rotate_template, scale_template

FLAG_NAMES = ["tracked", "tracked, jump", "reacquired", "low NCC", "ambiguous",
              "search edge", "collision", "outside frame", "not analysed"]
"""Per-frame status of a point; index = code. Codes 0-2 keep the position,
codes 3-8 store NaN. Code 8 is new: frames outside the analysed range."""

FLAG_HELP = [
    "Confident match.",
    "Kept, but it moved much more than recently (for example motion starting): review.",
    "Found again after a gap.",
    "No good match: the peak NCC is below the minimum.",
    "A second peak is nearly as good, usually a neighbouring marker inside the window.",
    "The best match is on the window border: the point moved further than the window allows.",
    "Two points landed on the same spot; the less confident one is dropped.",
    "The search window is outside the frame.",
    "Frame outside the analysed range.",
]

TEMPLATE_SOURCE_NAMES = ["none", "original", "current"]
TEMPLATE_SHAPES = ["square", "circle"]
UPDATE_MODES = ["Anchored", "Fixed", "Every frame"]
SUBPIXEL_METHODS = ["Gaussian", "Parabolic"]
RECOVERY_MODES = ["rigid", "independent"]


@dataclass
class TrackParams:
    """Tracking parameters. Defaults are the MATLAB defaults; searchHalfPx is
    set from the marker size at setup (0.4 x median diameter, at least 5)."""
    searchHalfPx: float = 18.0
    nccMin: float = 0.7
    marginMin: float = 0.1
    maxCoast: int = 8
    updateMode: str = "Anchored"
    subpixel: str = "Gaussian"
    templatePad: float = 0.5        # background on each side, fraction of the diameter
    scaleStep: float = 0.02         # original template also tried this much smaller and larger
    updateNccMin: float = 0.9       # anchored mode refreshes the current template only above this
    # Fixed in the MATLAB code, exposed under Advanced here (defaults unchanged):
    exclusionFactor: float = 0.5    # exclusion radius and collision distance, fraction of the diameter
    recovery: str = "rigid"         # 'rigid': lost points follow the others' mean motion (delta EE);
                                    # 'independent': they keep their own extrapolation
    # Robust tracking (not in the MATLAB code; off = MATLAB behaviour):
    robust: bool = False            # see track_frame: several predictions per point, group search when
                                    # every point is lost, templates cropped at the image border, and a
                                    # 'jump' or 'reacquired' step does not set the velocity
    lostSearchMax: float = 6.0      # robust: the group search for lost points reaches at most this many
                                    # search half-sizes from where they were last seen
    # Rotation (not in the MATLAB code; defaults = MATLAB behaviour):
    templateShape: str = "square"   # 'circle': only the template pixels within the inscribed circle are compared,
                                    # so the compared area is the same at any rotation (corners turn the most)
    rotationStep: float = 0.0       # degrees; > 0: the original template is also tried turned this much each way
                                    # from its last best angle (as scaleStep for size); implies a circular template
    maxRotation: float = 30.0       # degrees: the original template is never turned further than this

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrackParams":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        p = cls(**known)
        p.maxCoast = int(round(p.maxCoast))
        return p


@dataclass
class CameraConfig:
    """Everything needed to track one camera (the MATLAB TMConfig_CamN cfg)."""
    camera: int
    point_names: list[str]
    point_type: list[str]                  # 'marker' | 'feature'
    size_px: np.ndarray                    # marker diameter (features: template size / 2)
    feature_template_px: np.ndarray        # NaN for markers
    initial_xy: np.ndarray                 # (M, 2), on the start frame
    params: TrackParams = field(default_factory=TrackParams)
    templates: list[np.ndarray] = field(default_factory=list)
    anchors: np.ndarray | None = None
    start_frame: int = 0                   # 0-based frame the points were set on (MATLAB: 0)

    @property
    def M(self) -> int:
        return len(self.point_names)


def template_size(cfg: CameraConfig, i: int) -> int:
    if cfg.point_type[i] == "marker":
        return 2 * int(round_half_away(cfg.size_px[i] * (1 + 2 * cfg.params.templatePad) / 2)) + 1
    return int(cfg.feature_template_px[i])


def round_half_away(x: float) -> float:
    return math.copysign(math.floor(abs(x) + 0.5), x)


def make_templates(cfg: CameraConfig, frame: np.ndarray) -> bool:
    """Original templates from the start frame. Returns False if one leaves the
    frame or has no contrast (cfg is then left unchanged)."""
    tpls, anchors = [], np.full((cfg.M, 2), np.nan)
    for i in range(cfg.M):
        tpl, a = cut_template(frame, cfg.initial_xy[i], template_size(cfg, i))
        if tpl is None:
            return False
        tpls.append(tpl)
        anchors[i] = a
    cfg.templates, cfg.anchors = tpls, anchors
    return True


@dataclass
class TrackerState:
    last: np.ndarray
    lastT: np.ndarray
    prev: np.ndarray
    prevT: np.ndarray
    steps: np.ndarray            # recent frame-to-frame displacements (M, 5)
    cur: list                    # current (updated) templates
    curAnchor: np.ndarray
    scale: np.ndarray            # best-matching scale of the original template
    G: np.ndarray                # cumulative mean motion of the tracked points
    lastG: np.ndarray            # G when each point was last tracked
    lastStep: np.ndarray | None = None   # (M, 2) last frame-to-frame displacement (robust predictions)
    peakRef: np.ndarray | None = None    # (M,) typical NCC of each point's accepted matches (robust)
    angle: np.ndarray | None = None      # (M,) best rotation of the original template, degrees (rotationStep)

    def copy(self) -> "TrackerState":
        s = copy.copy(self)
        for k in ("last", "lastT", "prev", "prevT", "steps", "curAnchor", "scale", "G", "lastG", "lastStep", "peakRef", "angle"):
            if getattr(self, k) is not None:
                setattr(s, k, getattr(self, k).copy())
        s.cur = list(self.cur)   # arrays are replaced, never modified in place
        return s


def initial_state(cfg: CameraConfig) -> TrackerState:
    """State before the first tracked frame: every point last seen at its setup
    position on the frame before, with no velocity yet. MATLAB's frame counter t
    is 1-based (t = frame index + 1), so lastT starts at start_frame."""
    M = cfg.M
    return TrackerState(
        last=np.array(cfg.initial_xy, dtype=float).copy(),
        lastT=np.full(M, float(cfg.start_frame)),
        prev=np.full((M, 2), np.nan),
        prevT=np.full(M, np.nan),
        steps=np.full((M, 5), np.nan),
        cur=list(cfg.templates),
        curAnchor=np.array(cfg.anchors, dtype=float).copy(),
        scale=np.ones(M),
        G=np.zeros(2),
        lastG=np.zeros((M, 2)),
        lastStep=np.full((M, 2), np.nan),
        peakRef=np.full(M, np.nan),
        angle=np.zeros(M),
    )


@dataclass
class FrameOutput:
    xy: np.ndarray
    pred: np.ndarray
    R: np.ndarray
    peak: np.ndarray
    margin: np.ndarray
    resid: np.ndarray
    src: np.ndarray
    flag: np.ndarray
    scale: np.ndarray
    box: np.ndarray
    surf: list   # per point: dict(V, p0, src) or None
    origPeak: np.ndarray | None = None   # original template's NCC of the accepted match
    origXY: np.ndarray | None = None     # where the original template matched best
    angle: np.ndarray | None = None      # best rotation of the original template (rotationStep)


def failure_code(m: Match, P: TrackParams) -> int:
    """0 = confident match; otherwise the flag code explaining the rejection."""
    if math.isnan(m.peak):
        return 7
    if m.edge:
        return 5
    if m.peak < P.nccMin:
        return 3
    if m.margin < P.marginMin:
        return 4
    return 0


def _circle(P: TrackParams) -> bool:
    return P.templateShape == "circle" or P.rotationStep > 0


def _radius(cfg: CameraConfig, i: int, f: float):
    """Circular template: radius of the inscribed circle of point i's template at scale f (None = square)."""
    return 0.5 * (cfg.templates[i].shape[0] - 1) * f if _circle(cfg.params) else None


def _angle(st: TrackerState, i: int) -> float:
    return float(st.angle[i]) if st.angle is not None and np.isfinite(st.angle[i]) else 0.0


def original_template(cfg: CameraConfig, i: int, f: float, ang: float = 0.0):
    """Point i's original template at scale f, turned by ang degrees: (tpl, anchor, circle radius or None)."""
    tpl, a = scale_template(cfg.templates[i], cfg.anchors[i], f)
    if ang:
        tpl = rotate_template(tpl, a, ang)
    return tpl, a, _radius(cfg, i, f)


def match_point(frame, cfg: CameraConfig, st: TrackerState, i: int, pred, R: float, avoid):
    """Match point i with the template(s) of the update mode.

    Anchored mode correlates both: the original is used whenever it is
    confident (drift-free), otherwise the current one. Returns (best,
    curPeak, origScale). A disc correlated with a template of the wrong size
    gives a flat-topped peak on which the maximum wanders, so the original is
    also tried slightly smaller and larger than its last best scale.
    """
    P = cfg.params
    r0 = P.exclusionFactor * cfg.size_px[i]
    if P.updateMode == "Fixed":
        sources = (1,)
    elif P.updateMode == "Every frame":
        sources = (2,)
    else:
        sources = (1, 2)
    if P.scaleStep == 0:
        scales = [st.scale[i]]
    else:
        scales = [st.scale[i] * (1 + P.scaleStep) ** e for e in (-1, 0, 1)]
    a0 = _angle(st, i)
    trials = [(f, a0) for f in scales]
    if P.rotationStep > 0:
        trials += [(st.scale[i], a0 + d) for d in (-P.rotationStep, P.rotationStep) if abs(a0 + d) <= P.maxRotation]
    best = None
    cur_peak = math.nan
    orig_scale = math.nan
    orig_peak = math.nan
    orig_xy = None
    orig_m = None
    for s in sources:
        if s == 1:
            m = None
            for f, ang in trials:
                f = min(max(f, 0.5), 2.0)
                tpl, a, rad = original_template(cfg, i, f, ang)
                if P.robust:
                    tpl, a = crop_to_frame(tpl, a, pred, R, frame.shape, 0.5 * cfg.size_px[i] * f + 1)
                mf = match_template(frame, tpl, a, pred, R, avoid, r0, P.subpixel, radius=rad)
                mf.scale, mf.angle = f, ang
                if m is None or math.isnan(m.peak) or mf.peak > m.peak:
                    m = mf
            orig_scale = m.scale
            orig_peak = m.peak
            orig_xy = m.xy
            orig_m = m
        else:
            tpl, a = st.cur[i], st.curAnchor[i]
            rad = _radius(cfg, i, st.scale[i])
            if P.robust:
                tpl, a = crop_to_frame(tpl, a, pred, R, frame.shape, 0.5 * cfg.size_px[i] * st.scale[i] + 1)
            m = match_template(frame, tpl, a, pred, R, avoid, r0, P.subpixel, radius=rad)
            cur_peak = m.peak
        m.src = s
        m.code = failure_code(m, P)
        if best is None or (best.code != 0 and (m.code == 0 or math.isnan(best.peak) or m.peak > best.peak)):
            best = m
    if P.robust and best.src == 2 and best.code == 0 and orig_m is not None:
        # The original is judged near the current template's match only: its best peak in the whole
        # window may be a neighbouring marker.
        f = orig_m.scale
        tpl, a, rad = original_template(cfg, i, f, orig_m.angle)
        rr = REANCHOR_FRAC * cfg.size_px[i] * f
        tpl, a = crop_to_frame(tpl, a, best.xy, rr, frame.shape, 0.5 * cfg.size_px[i] * f + 1)
        loc = match_template(frame, tpl, a, best.xy, rr, None, r0, P.subpixel, with_margin=False, radius=rad)
        loc.scale = f
    else:
        loc = None
    if loc is not None and np.isfinite(loc.peak) and not loc.edge and loc.peak >= REANCHOR_PEAK:
        # Robust re-anchoring: the current template found the marker (confidently), and the original,
        # though below nccMin because the marker looks different now, peaks at nearly the same place.
        # The original's position does not drift; the current template's does (it is re-cut at its
        # own match every frame, and the offsets add up: several px on real footage). Report the
        # original's position, so the current template is also refreshed there.
        best.xy = loc.xy.copy()
        best.box = loc.box.copy()
        best.scale = loc.scale
        best.src = 1
        orig_peak, orig_xy = loc.peak, loc.xy
    best.orig_angle = orig_m.angle if orig_m is not None else math.nan
    best.orig_peak = orig_peak
    best.orig_xy = orig_xy
    return best, cur_peak, orig_scale


def _accept(o: FrameOutput, i: int, best: Match, keep_surfaces: bool, pss: int, st: TrackerState):
    """Record point i's match in the frame output (flags 0, 1, 2 or the failure code)."""
    o.peak[i] = best.peak
    o.margin[i] = best.margin
    if keep_surfaces:
        o.surf[i] = {"V": best.V, "p0": best.p0, "src": best.src}
    o.flag[i] = best.code
    if best.code == 0:
        o.xy[i] = best.xy
        o.box[i] = best.box
        o.src[i] = best.src
        if o.origPeak is not None:
            o.origPeak[i] = best.orig_peak
            if best.orig_xy is not None:
                o.origXY[i] = best.orig_xy
        o.resid[i] = float(np.hypot(*(best.xy - o.pred[i])))
        if o.angle is not None:
            o.angle[i] = best.orig_angle
        if pss == 2:
            o.flag[i] = 2
        else:
            med = np.nan if np.all(np.isnan(st.steps[i])) else np.nanmedian(st.steps[i])
            lim = 3 * (0.0 if np.isnan(med) else max(med, 0.0)) + 2
            if o.resid[i] > lim:
                o.flag[i] = 1   # kept, but far more than the recent motion: review


def _confident(m: Match, st: TrackerState, i: int, P: TrackParams) -> bool:
    """Robust: a match found away from the normal prediction must look like the
    point usually does (NCC near its typical value) and be clearly unique;
    otherwise an edge or a neighbour passing the normal thresholds is taken."""
    if m.code != 0:
        return False
    ref = st.peakRef[i] if st.peakRef is not None and np.isfinite(st.peakRef[i]) else P.nccMin
    return m.peak >= max(P.nccMin, ref - ALT_PEAK_DROP) and m.margin >= ALT_MARGIN * P.marginMin


ALT_PEAK_DROP = 0.08   # robust: alternative predictions need an NCC within this of the point's typical NCC
ALT_MARGIN = 2.0       # robust: ... and a margin of this many marginMin
REANCHOR_PEAK = 0.55   # robust: the original's position is used when its NCC is at least this
REANCHOR_FRAC = 0.35   # ... and it lies within this fraction of the diameter of the current template's match


def _rigid_prediction(o: FrameOutput, st: TrackerState, i: int):
    """Where point i is if it moved like the points already matched this frame."""
    moved = np.all(np.isfinite(o.xy), axis=1)
    moved[i] = False
    if not moved.any():
        return None
    return st.last[i] + np.mean(o.xy[moved] - st.last[moved], axis=0)


def _other_predictions(frame, cfg: CameraConfig, st: TrackerState, o: FrameOutput, i: int, R: float,
                       best: Match, cur_peak, scale, pss: int, gap):
    """Robust: the constant-velocity prediction failed. Try point i where it
    was last seen (it stopped or reversed) and where its last step would take
    it (the velocity changed); keep the most confident match."""
    hyps = [st.last[i]]
    if np.all(np.isfinite(st.lastStep[i])):
        hyps.append(st.last[i] + st.lastStep[i] * min(gap[i], cfg.params.maxCoast))
    rig = _rigid_prediction(o, st, i)
    if rig is not None:
        hyps.append(rig)
    avoid = o.xy[np.all(np.isfinite(o.xy), axis=1)]
    avoid = avoid if len(avoid) else None
    out = (best, cur_peak, scale)
    for h in hyps:
        if np.hypot(*(h - o.pred[i])) < 0.5:
            continue
        m, cp, sc = match_point(frame, cfg, st, i, h, R, avoid)
        if _confident(m, st, i, cfg.params) and (out[0].code != 0 or m.peak > out[0].peak):
            out = (m, cp, sc)
    return out


def group_search(frame, cfg: CameraConfig, st: TrackerState, idx, t: int):
    """Robust recovery when no point of the camera was found: the shift that
    makes the lost points' original templates match best on average, searched
    up to the distance they can have moved since they were last seen (one
    search half-size more per frame lost, plus recent speed x frames lost, at
    most lostSearchMax search half-sizes). Matching the
    pattern rather than each point alone keeps identities: a single marker
    would also match its neighbours. Returns the shift, or None when the best
    one is not confident (mean NCC below nccMin) or not unique (margin)."""
    P = cfg.params
    idx = [i for i in idx if np.all(np.isfinite(st.last[i]))]
    if not idx:
        return None
    gap = float(np.max(t - st.lastT[idx]))
    steps = st.steps[idx]
    vmax = float(np.nanmax(steps)) if np.isfinite(steps).any() else P.searchHalfPx
    reach = P.searchHalfPx * (1 + gap) + 1.5 * vmax * gap      # grows even if it was at rest before
    reach = min(reach, max(P.lostSearchMax, 2.0) * P.searchHalfPx)
    K = int(math.ceil(reach)) + 2
    acc = np.zeros((2 * K + 1, 2 * K + 1))
    cnt = np.zeros_like(acc)
    r0 = P.exclusionFactor * float(np.min(cfg.size_px[idx]))
    for i in idx:
        tpl, a, rad = original_template(cfg, i, st.scale[i], _angle(st, i))
        tpl, a = crop_to_frame(tpl, a, st.last[i], reach, frame.shape, 0.5 * cfg.size_px[i] * st.scale[i] + 1)
        m = match_template(frame, tpl, a, st.last[i], reach, None, r0, P.subpixel, with_margin=False, radius=rad)
        if m.V is None:
            continue
        off = np.round(m.p0 - st.last[i]).astype(int) + K       # shift of V[0, 0] in the grid
        r0_, c0_ = off[1], off[0]
        nr, nc = m.V.shape
        ra, rb = max(r0_, 0), min(r0_ + nr, 2 * K + 1)
        ca, cb = max(c0_, 0), min(c0_ + nc, 2 * K + 1)
        if ra >= rb or ca >= cb:
            continue
        acc[ra:rb, ca:cb] += m.V[ra - r0_:rb - r0_, ca - c0_:cb - c0_]
        cnt[ra:rb, ca:cb] += 1
    n = cnt.max()
    if n == 0:
        return None
    full = cnt >= max(1, n)
    mean = np.where(full, acc / np.maximum(cnt, 1), -np.inf)
    rr, cc = np.unravel_index(np.argmax(mean), mean.shape)
    peak = mean[rr, cc]
    if not np.isfinite(peak) or peak < P.nccMin:
        return None
    from .imgproc import regional_max
    ys, xs = np.mgrid[0:mean.shape[0], 0:mean.shape[1]]
    finite = np.where(np.isfinite(mean), mean, -1.0)
    others = regional_max(finite) & np.isfinite(mean) & (np.hypot(xs - cc, ys - rr) >= r0)
    best_other = max(float(finite[others].max()), 0.0) if others.any() else 0.0
    if peak - best_other < P.marginMin:
        return None
    return np.array([cc - K, rr - K], dtype=float)


def track_frame(st: TrackerState, frame: np.ndarray, t: int, cfg: CameraConfig,
                keep_surfaces: bool = False) -> tuple[TrackerState, FrameOutput]:
    """Track every point in frame t (MATLAB's 1-based frame counter).

    Points tracked in frame t-1 are matched first, with a constant-velocity
    prediction. Points coasting after a failure are then searched in an
    enlarged window with the others' new positions masked out, so a
    reacquisition cannot land on a neighbour. Coasting points keep their
    constant-velocity prediction for maxCoast frames; after that (lost) they
    are predicted to have moved with the mean motion of the points just
    matched (recovery = 'rigid', the MATLAB behaviour for a translating end
    effector). Positions are committed only after the collision check.
    With params.robust (an option; off reproduces MATLAB exactly):
      - a point the velocity prediction misses is also searched where it was
        last seen, where its last step would take it, and where the points
        already matched say it is (rigid motion); the most confident wins
      - when no point of the camera is found, the points are searched for
        together as a pattern (group_search), over the distance they can have
        moved since they were last seen
      - templates are cropped at the image border, so markers close to it stay
        trackable
      - a 'jump' or 'reacquired' step keeps the previous velocity instead of
        becoming the new one
    The state is updated in place and also returned.
    """
    P = cfg.params
    M = cfg.M
    with np.errstate(invalid="ignore", divide="ignore"):
        vel = (st.last - st.prev) / (st.lastT - st.prevT)[:, None]
    vel[np.isnan(vel)] = 0
    gap = t - st.lastT                                         # 1 while tracking normally
    pred = st.last + vel * np.minimum(gap, P.maxCoast)[:, None]
    R = P.searchHalfPx * (1 + np.minimum(gap - 1, P.maxCoast) / P.maxCoast)   # grows to 2x while coasting
    o = FrameOutput(
        xy=np.full((M, 2), np.nan), pred=pred, R=R, peak=np.full(M, np.nan), margin=np.full(M, np.nan),
        resid=np.full(M, np.nan), src=np.zeros(M, np.uint8), flag=np.zeros(M, np.uint8),
        scale=np.full(M, np.nan), box=np.full((M, 4), np.nan), surf=[None] * M, origPeak=np.full(M, np.nan),
        origXY=np.full((M, 2), np.nan), angle=np.full(M, np.nan))
    cur_peak = np.full(M, np.nan)
    G = st.G.copy()
    for pss in (1, 2):
        if pss == 1:
            idx = np.flatnonzero(gap == 1)
        else:
            idx = np.flatnonzero(gap > 1)
            moved = np.all(np.isfinite(o.xy), axis=1)
            if moved.any():
                G = st.G + np.mean(o.xy[moved] - st.last[moved], axis=0)
                if P.recovery == "rigid":
                    lost = idx[gap[idx] > P.maxCoast]
                    o.pred[lost] = st.last[lost] + G - st.lastG[lost]
        for i in idx:
            avoid = o.xy[np.all(np.isfinite(o.xy), axis=1)] if pss == 2 else None
            best, cur_peak[i], o.scale[i] = match_point(frame, cfg, st, i, o.pred[i], R[i], avoid)
            if P.robust and best.code != 0:
                best, cur_peak[i], o.scale[i] = _other_predictions(frame, cfg, st, o, i, R[i], best, cur_peak[i],
                                                                   o.scale[i], pss, gap)
            _accept(o, i, best, keep_surfaces, pss, st)
        if P.robust and pss == 1:
            # Points the velocity prediction missed: try again where the points matched so far say
            # they are (rigid motion), now that those are known.
            for i in idx[o.flag[idx] != 0]:
                hyp = _rigid_prediction(o, st, i)
                if hyp is None:
                    continue
                avoid = o.xy[np.all(np.isfinite(o.xy), axis=1)]
                m, cp, sc = match_point(frame, cfg, st, i, hyp, R[i], avoid)
                if _confident(m, st, i, P):
                    cur_peak[i], o.scale[i] = cp, sc
                    _accept(o, i, m, keep_surfaces, pss, st)
    if P.robust:
        lost = np.flatnonzero(~np.all(np.isfinite(o.xy), axis=1))
        if lost.size and not np.all(np.isfinite(o.xy), axis=1).any():
            # Nothing in the camera was found: search for the points together, as a rigid pattern, over
            # the distance they can have moved since they were last seen.
            shift = group_search(frame, cfg, st, lost, t)
            if shift is not None:
                for i in lost:
                    avoid = o.xy[np.all(np.isfinite(o.xy), axis=1)]
                    o.pred[i] = st.last[i] + shift
                    m, cp, sc = match_point(frame, cfg, st, i, o.pred[i], P.searchHalfPx, avoid)
                    if _confident(m, st, i, P):
                        cur_peak[i], o.scale[i] = cp, sc
                        _accept(o, i, m, keep_surfaces, 2, st)
                moved = np.all(np.isfinite(o.xy), axis=1)
                if moved.any():
                    G = st.G + np.mean(o.xy[moved] - st.last[moved], axis=0)
    # Two points closer than the collision distance: one has jumped onto the other.
    for a in range(M - 1):
        for b in range(a + 1, M):
            d = np.hypot(*(o.xy[a] - o.xy[b]))
            if d < P.exclusionFactor * min(cfg.size_px[a], cfg.size_px[b]):
                j = b if o.peak[b] < o.peak[a] else a   # the less confident one; ties drop the first
                o.xy[j] = np.nan
                o.box[j] = np.nan
                o.src[j] = 0
                o.flag[j] = 6
    st.G = G
    for i in np.flatnonzero(np.all(np.isfinite(o.xy), axis=1)):
        st.steps[i] = np.concatenate(([np.hypot(*(o.xy[i] - st.last[i])) / gap[i]], st.steps[i, :-1]))
        if st.lastStep is not None:
            st.lastStep[i] = (o.xy[i] - st.last[i]) / gap[i]
        if st.peakRef is not None and o.flag[i] == 0:
            st.peakRef[i] = o.peak[i] if np.isnan(st.peakRef[i]) else 0.9 * st.peakRef[i] + 0.1 * o.peak[i]
        if P.robust and o.flag[i] in (1, 2):
            # An abnormal step (sudden jump, or found again after a gap) is not trusted as the velocity:
            # the next prediction continues with the velocity from before it. A jerk that rebounds then
            # stays inside the window instead of being extrapolated further.
            st.prev[i] = o.xy[i] - vel[i]
            st.prevT[i] = t - 1
        else:
            st.prev[i] = st.last[i]
            st.prevT[i] = st.lastT[i]
        st.last[i] = o.xy[i]
        st.lastT[i] = t
        st.lastG[i] = G
        if not np.isnan(o.scale[i]):
            st.scale[i] = o.scale[i]
        if st.angle is not None and np.isfinite(o.angle[i]):
            st.angle[i] = o.angle[i]
        # Anchored: the current template is refreshed while it still matches
        # well itself, cut at the accepted (drift-free when possible) position.
        refresh = P.updateMode == "Every frame" or (P.updateMode == "Anchored" and cur_peak[i] >= P.updateNccMin)
        if refresh and P.robust and P.updateMode == "Anchored" and o.src[i] == 2:
            # Robust: the position came from the current template alone; the original does not agree
            # on where the marker is (partly covered, or something else in view). Keep the last current
            # template instead of re-cutting it at a position that may be off: it would end up
            # following the occluder.
            refresh = False
        if refresh:
            tpl, a = cut_template(frame, o.xy[i], cfg.templates[i].shape[0])
            if tpl is not None:
                st.cur[i] = tpl
                st.curAnchor[i] = a
    return st, o
