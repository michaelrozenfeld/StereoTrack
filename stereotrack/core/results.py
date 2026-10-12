"""Run results: the content of MATLAB's TMResults.mat, saved as results.npz
(arrays) + run.json (metadata), with exports to CSV and a MATLAB-compatible
TMResults.mat."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from .tracker import FLAG_NAMES, TEMPLATE_SOURCE_NAMES

CAM_ARRAYS = ("X", "Y", "predX", "predY", "searchHalfPx", "peakNCC", "peakMargin", "predictionErrorPx",
              "originalTemplateScale", "templateSource", "flag", "templateBox", "Xf", "Yf", "interpolated")


@dataclass
class CameraResult:
    camera: int
    video_path: str
    record_rate_hz: float
    n_frames: int
    X: np.ndarray
    Y: np.ndarray
    predX: np.ndarray
    predY: np.ndarray
    searchHalfPx: np.ndarray
    peakNCC: np.ndarray
    peakMargin: np.ndarray
    predictionErrorPx: np.ndarray
    originalTemplateScale: np.ndarray
    templateSource: np.ndarray
    flag: np.ndarray
    templateBox: np.ndarray
    Xf: np.ndarray | None = None
    Yf: np.ndarray | None = None
    interpolated: np.ndarray | None = None
    config: dict = field(default_factory=dict)

    @classmethod
    def empty(cls, camera, video_path, rate, n, M):
        nan = lambda *s: np.full(s, np.nan)  # noqa: E731
        return cls(camera=camera, video_path=video_path, record_rate_hz=rate, n_frames=n,
                   X=nan(n, M), Y=nan(n, M), predX=nan(n, M), predY=nan(n, M), searchHalfPx=nan(n, M),
                   peakNCC=nan(n, M), peakMargin=nan(n, M), predictionErrorPx=nan(n, M),
                   originalTemplateScale=nan(n, M), templateSource=np.zeros((n, M), np.uint8),
                   flag=np.zeros((n, M), np.uint8), templateBox=nan(n, M, 4))

    def truncate(self, n: int):
        for k in CAM_ARRAYS:
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, v[:n])
        self.n_frames = n

    def xy(self, filled: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if filled and self.Xf is not None:
            return self.Xf, self.Yf
        return self.X, self.Y

    def tracking_rate(self) -> np.ndarray:
        """% of frames with a position (raw), per point."""
        return 100 * np.mean(np.isfinite(self.X), axis=0) if self.n_frames else np.zeros(self.X.shape[1])


@dataclass
class RunResults:
    point_names: list[str]
    cams: list[CameraResult]
    params: dict                                  # run parameters (export, thresholds, …)
    epipolarPx: np.ndarray | None = None
    reprojectionPx: np.ndarray | None = None
    epipolarFlag: np.ndarray | None = None
    reprojectionFlag: np.ndarray | None = None
    calibration: dict | None = None               # StereoCalibration.to_dict()
    output_frame: dict | None = None
    scale: dict | None = None                     # ScaleCalibration.to_dict() (2D runs)
    warnings: list[str] = field(default_factory=list)
    created: str = ""
    run_dir: str = ""
    txt_dir: str = ""
    software: str = ""
    elapsed_s: float = 0.0

    @property
    def M(self) -> int:
        return len(self.point_names)

    @property
    def stereo(self) -> bool:
        return len(self.cams) == 2 and self.epipolarPx is not None

    @property
    def use_filled(self) -> bool:
        return self.params.get("exportTracks", "Raw") == "Gap-filled"

    @property
    def n_common(self) -> int:
        return min(c.n_frames for c in self.cams)

    def scale_object(self):
        if not self.scale:
            return None
        from .scale import ScaleCalibration
        return ScaleCalibration.from_dict(self.scale)

    def calibration_object(self):
        if not self.calibration:
            return None
        from .calibration import StereoCalibration
        return StereoCalibration.from_dict(self.calibration)

    # -- persistence ----------------------------------------------------------
    def save(self, run_dir: str | None = None):
        run_dir = run_dir or self.run_dir
        os.makedirs(run_dir, exist_ok=True)
        arrays = {}
        for i, c in enumerate(self.cams):
            for k in CAM_ARRAYS:
                v = getattr(c, k)
                if v is not None:
                    arrays[f"cam{i + 1}_{k}"] = v
        for k in ("epipolarPx", "reprojectionPx", "epipolarFlag", "reprojectionFlag"):
            v = getattr(self, k)
            if v is not None:
                arrays[k] = v
        np.savez_compressed(os.path.join(run_dir, "results.npz"), **arrays)
        meta = {
            "format": "StereoTrack run", "version": 1, "software": self.software, "created": self.created,
            "point_names": self.point_names, "params": self.params, "calibration": self.calibration,
            "output_frame": self.output_frame, "scale": self.scale, "warnings": self.warnings, "txt_dir": os.path.relpath(self.txt_dir, run_dir) if self.txt_dir else "",
            "elapsed_s": self.elapsed_s, "flag_names": FLAG_NAMES, "template_source_names": TEMPLATE_SOURCE_NAMES,
            "cameras": [{"camera": c.camera, "video_path": c.video_path, "record_rate_hz": c.record_rate_hz,
                         "n_frames": c.n_frames, "config": c.config} for c in self.cams],
        }
        with open(os.path.join(run_dir, "run.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=_json_default)
        self.run_dir = run_dir

    @classmethod
    def load(cls, run_dir: str) -> "RunResults":
        with open(os.path.join(run_dir, "run.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        z = np.load(os.path.join(run_dir, "results.npz"))
        cams = []
        for i, cm in enumerate(meta["cameras"]):
            kw = {k: (z[f"cam{i + 1}_{k}"] if f"cam{i + 1}_{k}" in z else None) for k in CAM_ARRAYS}
            cams.append(CameraResult(camera=cm["camera"], video_path=cm["video_path"],
                                     record_rate_hz=cm["record_rate_hz"], n_frames=cm["n_frames"],
                                     config=cm.get("config", {}), **kw))
        g = lambda k: z[k] if k in z else None  # noqa: E731
        txt = meta.get("txt_dir", "")
        return cls(point_names=meta["point_names"], cams=cams, params=meta["params"],
                   epipolarPx=g("epipolarPx"), reprojectionPx=g("reprojectionPx"),
                   epipolarFlag=g("epipolarFlag"), reprojectionFlag=g("reprojectionFlag"),
                   calibration=meta.get("calibration"), output_frame=meta.get("output_frame"), scale=meta.get("scale"),
                   warnings=meta.get("warnings", []), created=meta.get("created", ""), run_dir=run_dir,
                   txt_dir=os.path.join(run_dir, txt) if txt else "", software=meta.get("software", ""),
                   elapsed_s=meta.get("elapsed_s", 0.0))

    # -- exports ----------------------------------------------------------------
    def export_matlab(self, path: str):
        """TMResults.mat with MATLAB's field names (scipy savemat), so existing
        MATLAB scripts can read StereoTrack runs. Strings become char arrays."""
        from scipy.io import savemat
        cams = []
        for c in self.cams:
            d = {k: getattr(c, k) for k in CAM_ARRAYS if getattr(c, k) is not None}
            d["templateSource"] = d["templateSource"].astype(np.uint8)
            d["flag"] = d["flag"].astype(np.uint8)
            d["nFrames"] = float(c.n_frames)
            cams.append(d)
        cam_struct = np.empty((1, len(cams)), dtype=object)
        for i, d in enumerate(cams):
            cam_struct[0, i] = d
        cfgs = np.empty((1, len(self.cams)), dtype=object)
        for i, c in enumerate(self.cams):
            cf = dict(c.config)
            cf.pop("templates", None)
            cf["videoPath"] = c.video_path
            cf["camera"] = float(c.camera)
            cf["recordRateHz"] = float(c.record_rate_hz)
            cfgs[0, i] = _matlabify(cf)
        results = {
            "pointNames": np.array(self.point_names, dtype=object).reshape(1, -1),
            "flagNames": np.array(FLAG_NAMES, dtype=object).reshape(1, -1),
            "templateSourceNames": np.array(TEMPLATE_SOURCE_NAMES, dtype=object).reshape(1, -1),
            "cam": _struct_array(cams),
            "params": _matlabify(self.params),
            "config": _struct_array([_matlabify(dict(c.config, videoPath=c.video_path, camera=float(c.camera),
                                                     recordRateHz=float(c.record_rate_hz)))
                                     for c in self.cams], drop=("templates",)),
            "calibrationFile": (self.calibration or {}).get("source", ""),
            "warnings": np.array(self.warnings or [""], dtype=object).reshape(1, -1),
            "software": self.software,
        }
        for k in ("epipolarPx", "reprojectionPx", "epipolarFlag", "reprojectionFlag"):
            v = getattr(self, k)
            if v is not None:
                results[k] = v
        savemat(path, {"results": results}, do_compression=True, long_field_names=True)

    def frame_table(self, filled: bool = False) -> tuple[list[str], np.ndarray]:
        """Every frame: per camera and point x, y, flag, NCC; stereo errors."""
        n = max(c.n_frames for c in self.cams)
        cols, data = ["Frame", "Time_s"], [np.arange(n), np.arange(n) / self.cams[0].record_rate_hz]
        for c in self.cams:
            X, Y = c.xy(filled)
            for m, name in enumerate(self.point_names):
                for lab, arr in (("x_px", X), ("y_px", Y), ("flag", c.flag), ("peakNCC", c.peakNCC)):
                    col = np.full(n, np.nan)
                    col[:c.n_frames] = arr[:, m]
                    cols.append(f"Cam{c.camera}_{name}_{lab}")
                    data.append(col)
        if self.stereo:
            for m, name in enumerate(self.point_names):
                for lab, arr in (("epipolar_px", self.epipolarPx), ("reprojection_px", self.reprojectionPx)):
                    col = np.full(n, np.nan)
                    col[:arr.shape[0]] = arr[:, m]
                    cols.append(f"{name}_{lab}")
                    data.append(col)
        return cols, np.column_stack(data)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _matlabify(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _matlabify(v)
        elif isinstance(v, (list, tuple)) and v and all(isinstance(s, str) for s in v):
            out[k] = np.array(v, dtype=object).reshape(1, -1)
        elif isinstance(v, bool):
            out[k] = v
        elif v is None:
            out[k] = np.zeros((0, 0))
        elif isinstance(v, list):
            try:
                out[k] = np.array(v, dtype=float)
            except (TypeError, ValueError):
                continue
        else:
            out[k] = v
    return out


def _struct_array(dicts: list[dict], drop=()) -> np.ndarray:
    """1xN MATLAB struct array from dicts with the same keys."""
    keys = []
    for d in dicts:
        for k in d:
            if k not in keys and k not in drop:
                keys.append(k)
    arr = np.zeros((1, len(dicts)), dtype=[(k, object) for k in keys])
    for i, d in enumerate(dicts):
        for k in keys:
            v = d.get(k)
            arr[0, i][k] = np.zeros((0, 0)) if v is None else v
    return arr
