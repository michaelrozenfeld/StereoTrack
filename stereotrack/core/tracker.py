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

from .ncc import Match, cut_template, match_template, scale_template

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
    # Robust prediction (not in the MATLAB code; off = MATLAB behaviour):
    robust: bool = False            # a 'jump' or 'reacquired' step does not set the velocity, and the
                                    # search keeps growing when every point of the camera is lost
    lostSearchMax: float = 4.0      # robust: the lost-point window grows up to this many search half-sizes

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

    def copy(self) -> "TrackerState":
        s = copy.copy(self)
        for k in ("last", "lastT", "prev", "prevT", "steps", "curAnchor", "scale", "G", "lastG"):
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
    best = None
    cur_peak = math.nan
    orig_scale = math.nan
    for s in sources:
        if s == 1:
            m = None
            for f in scales:
                f = min(max(f, 0.5), 2.0)
                tpl, a = scale_template(cfg.templates[i], cfg.anchors[i], f)
                mf = match_template(frame, tpl, a, pred, R, avoid, r0, P.subpixel)
                mf.scale = f
                if m is None or math.isnan(m.peak) or mf.peak > m.peak:
                    m = mf
            orig_scale = m.scale
        else:
            m = match_template(frame, st.cur[i], st.curAnchor[i], pred, R, avoid, r0, P.subpixel)
            cur_peak = m.peak
        m.src = s
        m.code = failure_code(m, P)
        if best is None or (best.code != 0 and (m.code == 0 or math.isnan(best.peak) or m.peak > best.peak)):
            best = m
    return best, cur_peak, orig_scale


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
    With params.robust (an option; off reproduces MATLAB), a 'jump' or
    'reacquired' step keeps the previous velocity instead of becoming the new
    one, and when nothing in the camera is tracked the lost points' window
    keeps growing past 2x up to lostSearchMax.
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
        scale=np.full(M, np.nan), box=np.full((M, 4), np.nan), surf=[None] * M)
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
            if P.robust and (not moved.any() or P.recovery != "rigid"):
                # Nothing tracked to steer the lost points by (or independent points): beyond max coast the
                # window keeps growing instead of stopping at 2x, up to lostSearchMax.
                lost = idx[gap[idx] > P.maxCoast]
                grow = 2 + (gap[lost] - 1 - P.maxCoast) / P.maxCoast
                R[lost] = P.searchHalfPx * np.minimum(grow, max(P.lostSearchMax, 2.0))
        for i in idx:
            avoid = o.xy[np.all(np.isfinite(o.xy), axis=1)] if pss == 2 else None
            best, cur_peak[i], o.scale[i] = match_point(frame, cfg, st, i, o.pred[i], R[i], avoid)
            o.peak[i] = best.peak
            o.margin[i] = best.margin
            if keep_surfaces:
                o.surf[i] = {"V": best.V, "p0": best.p0, "src": best.src}
            o.flag[i] = best.code
            if best.code == 0:
                o.xy[i] = best.xy
                o.box[i] = best.box
                o.src[i] = best.src
                o.resid[i] = float(np.hypot(*(best.xy - o.pred[i])))
                if pss == 2:
                    o.flag[i] = 2
                else:
                    med = np.nan if np.all(np.isnan(st.steps[i])) else np.nanmedian(st.steps[i])
                    lim = 3 * (0.0 if np.isnan(med) else max(med, 0.0)) + 2
                    if o.resid[i] > lim:
                        o.flag[i] = 1   # kept, but far more than the recent motion: review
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
        # Anchored: the current template is refreshed while it still matches
        # well itself, cut at the accepted (drift-free when possible) position.
        if P.updateMode == "Every frame" or (P.updateMode == "Anchored" and cur_peak[i] >= P.updateNccMin):
            tpl, a = cut_template(frame, o.xy[i], cfg.templates[i].shape[0])
            if tpl is not None:
                st.cur[i] = tpl
                st.curAnchor[i] = a
    return st, o
