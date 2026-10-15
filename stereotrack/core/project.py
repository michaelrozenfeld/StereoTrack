"""Project model (*.stproj, JSON): cameras, calibration, points, settings,
runs. Qt-free so the CLI can use it too."""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

from .calibration import OutputFrame, StereoCalibration
from .scale import ScaleCalibration
from .pipeline import CameraJob, RunSettings
from .proanalyst import ALL_CAMERA_TOKENS
from .tracker import CameraConfig, TrackParams

PROJECT_EXT = ".stproj"
NAME_RE = re.compile(r"^[A-Za-z]\w*$")


def default_search_half(sizes) -> float:
    s = [v for v in sizes if v is not None and np.isfinite(v)]
    return float(max(5, round(0.4 * float(np.median(s))))) if s else 18.0


def resolve_moved(path: str, near: list[str], levels: int = 3) -> str:
    """A file recorded with an absolute path on another computer (lab PCs keep
    OneDrive user folders): if it is not there, look for the same file name in
    the given folders and up to `levels` parent folders of each. Returns the
    original path if nothing is found."""
    if not path or os.path.isfile(path):
        return path
    base = os.path.basename(path.replace("\\", "/"))
    seen = set()
    for d in near:
        d = os.path.abspath(d)
        for _ in range(levels + 1):
            if d not in seen:
                seen.add(d)
                cand = os.path.join(d, base)
                if os.path.isfile(cand):
                    return cand
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    return path


def validate_point_name(name: str, existing: list[str]) -> str:
    """'' if valid, else the reason (mk04 reads camera and feature from file names)."""
    if not NAME_RE.match(name or ""):
        return "Names use letters, digits and underscores and start with a letter."
    if any(t in name.lower() for t in ALL_CAMERA_TOKENS):
        return "Names must not contain camera tokens such as cam1/cam2: mk04 reads the camera from the file name."
    if name in existing:
        return "That name is already used."
    return ""


@dataclass
class PointCam:
    xy: list[float] | None = None
    type: str = "marker"                 # 'marker' | 'feature'
    size_px: float | None = None         # marker diameter; feature: template size / 2
    feature_template_px: int | None = None
    disc_ncc: float | None = None
    epi_before: float | None = None
    epi_after: float | None = None

    @property
    def placed(self) -> bool:
        return self.xy is not None


@dataclass
class Point:
    name: str
    color: str
    cams: dict[int, PointCam] = field(default_factory=dict)

    def cam(self, c: int) -> PointCam:
        if c not in self.cams:
            self.cams[c] = PointCam()
        return self.cams[c]


@dataclass
class CameraSetup:
    camera: int
    video: str = ""
    record_rate_hz: float = 0.0
    fps: float = 0.0
    frame_count: int = 0
    width: int = 0
    height: int = 0


class Project:
    def __init__(self, path: str = "", name: str = "Untitled"):
        self.path = path
        self.name = name
        self.cameras: list[CameraSetup] = [CameraSetup(1), CameraSetup(2)]
        self.single_camera = False
        self.calibration: StereoCalibration | None = None
        self.scale_calibration: ScaleCalibration | None = None   # 2D (one camera) pixel -> real units
        self.output_frame = OutputFrame()
        self.points: list[Point] = []
        self.marker_diameter_px = 45.0
        self.search_factor = 0.4
        self.params: TrackParams = TrackParams()
        self.per_camera_params: dict[int, TrackParams] | None = None   # Advanced: unlinked cameras
        self.search_override_px: dict[int, float] = {}
        self.run_settings = RunSettings()
        self.start_frame = 0
        self.end_frame: int | None = None
        self.runs: list[str] = []
        self.notes = ""
        self.dirty = False

    # -- paths -------------------------------------------------------------------
    @property
    def folder(self) -> str:
        return os.path.dirname(os.path.abspath(self.path)) if self.path else ""

    @property
    def runs_dir(self) -> str:
        return os.path.join(self.folder, "runs")

    def _rel(self, p: str) -> str:
        if not p or not self.path:
            return p
        try:
            r = os.path.relpath(p, self.folder)
            return r if not r.startswith("..\\..\\..") else p
        except ValueError:     # different drive
            return p

    def _abs(self, p: str) -> str:
        if not p:
            return p
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.folder, p))

    # -- cameras -------------------------------------------------------------------
    @property
    def active_cameras(self) -> list[CameraSetup]:
        return self.cameras[:1] if self.single_camera else self.cameras

    @property
    def camera_ids(self) -> list[int]:
        return [c.camera for c in self.active_cameras]

    @property
    def stereo(self) -> bool:
        return not self.single_camera and self.calibration is not None

    def set_video(self, cam: int, path: str):
        from .video import probe
        info = probe(path)
        c = self.cameras[cam - 1]
        rate_kept = c.record_rate_hz if c.record_rate_hz and c.video else 0
        c.video, c.fps, c.frame_count, c.width, c.height = path, info.fps, info.frame_count, info.width, info.height
        other = self.cameras[2 - cam]
        c.record_rate_hz = rate_kept or (other.record_rate_hz if other.video and other.record_rate_hz else info.fps)
        self.dirty = True

    # -- params --------------------------------------------------------------------
    def params_for(self, cam: int) -> TrackParams:
        base = self.per_camera_params.get(cam) if self.per_camera_params else None
        p = copy.deepcopy(base or self.params)
        if cam in self.search_override_px:
            p.searchHalfPx = float(self.search_override_px[cam])
        else:
            sizes = [pt.cams[cam].size_px for pt in self.points if cam in pt.cams and pt.cams[cam].placed]
            p.searchHalfPx = float(max(5, round(self.search_factor * float(np.median(sizes))))) if sizes \
                else default_search_half([self.marker_diameter_px])
        return p

    # -- points --------------------------------------------------------------------
    @property
    def point_names(self) -> list[str]:
        return [p.name for p in self.points]

    def add_point(self, name: str | None = None) -> Point:
        from .overlays import point_color
        if name is None:
            i = len(self.points) + 1
            name = f"point{i}"
            while name in self.point_names:
                i += 1
                name = f"point{i}"
        p = Point(name=name, color=point_color(len(self.points)))
        self.points.append(p)
        self.dirty = True
        return p

    def points_complete(self) -> bool:
        return bool(self.points) and all(p.cam(c).placed for p in self.points for c in self.camera_ids)

    def border_problems(self) -> list[str]:
        """Placed points whose template would leave the image (tracking could
        not start): one message per point and camera."""
        from .tracker import round_half_away
        out = []
        for c in self.active_cameras:
            if not (c.width and c.height):
                continue
            pad = self.params_for(c.camera).templatePad
            for p in self.points:
                pc = p.cam(c.camera)
                if not pc.placed:
                    continue
                if pc.type == "marker":
                    S = 2 * int(round_half_away((pc.size_px or 0) * (1 + 2 * pad) / 2)) + 1
                else:
                    S = int(pc.feature_template_px or 0)
                h = (S - 1) // 2
                qx, qy = int(round_half_away(pc.xy[0])) - h, int(round_half_away(pc.xy[1])) - h
                if qx < 1 or qy < 1 or qx + S - 1 > c.width or qy + S - 1 > c.height:
                    out.append(f"{p.name} in Camera {c.camera} is too close to the image border for its "
                               f"{S} px template: move it inwards or reduce the marker size / template padding.")
        return out

    def camera_config(self, cam: int) -> CameraConfig:
        pcs = [p.cam(cam) for p in self.points]
        if not all(pc.placed for pc in pcs):
            missing = [p.name for p, pc in zip(self.points, pcs) if not pc.placed]
            raise ValueError(f"Camera {cam}: place {', '.join(missing)} first.")
        return CameraConfig(
            camera=cam, point_names=self.point_names, point_type=[pc.type for pc in pcs],
            size_px=np.array([pc.size_px for pc in pcs], float),
            feature_template_px=np.array([pc.feature_template_px if pc.feature_template_px else np.nan for pc in pcs], float),
            initial_xy=np.array([pc.xy for pc in pcs], float), params=self.params_for(cam),
            start_frame=self.start_frame)

    def jobs(self) -> list[CameraJob]:
        out = []
        for c in self.active_cameras:
            if not c.video:
                raise ValueError(f"Camera {c.camera} has no video.")
            out.append(CameraJob(camera=c.camera, video_path=c.video, record_rate_hz=c.record_rate_hz,
                                 config=self.camera_config(c.camera)))
        return out

    def frame_range(self):
        if self.start_frame == 0 and self.end_frame is None:
            return None
        end = self.end_frame if self.end_frame is not None else 10 ** 9
        return (self.start_frame, end)

    # -- persistence ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": "StereoTrack project", "version": 1, "name": self.name,
            "single_camera": self.single_camera,
            "cameras": [{"camera": c.camera, "video": self._rel(c.video), "video_abs": c.video,
                         "record_rate_hz": c.record_rate_hz, "fps": c.fps, "frame_count": c.frame_count,
                         "width": c.width, "height": c.height} for c in self.cameras],
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "scale_calibration": self.scale_calibration.to_dict() if self.scale_calibration else None,
            "output_frame": self.output_frame.to_dict(),
            "points": [{"name": p.name, "color": p.color,
                        "cams": {str(c): pc.__dict__ for c, pc in p.cams.items()}} for p in self.points],
            "marker_diameter_px": self.marker_diameter_px,
            "search_factor": self.search_factor,
            "params": self.params.to_dict(),
            "per_camera_params": {str(k): v.to_dict() for k, v in self.per_camera_params.items()} if self.per_camera_params else None,
            "search_override_px": {str(k): v for k, v in self.search_override_px.items()},
            "run_settings": self.run_settings.to_dict(),
            "start_frame": self.start_frame, "end_frame": self.end_frame,
            "runs": [self._rel(r) for r in self.runs],
            "notes": self.notes,
        }

    def save(self, path: str | None = None):
        if path:
            self.path = path
        if not self.path:
            raise ValueError("No project path")
        os.makedirs(self.folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=_json_default)
        os.replace(tmp, self.path)
        self.dirty = False

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        p = cls(path=path, name=d.get("name", os.path.splitext(os.path.basename(path))[0]))
        p.single_camera = bool(d.get("single_camera", False))
        for i, cd in enumerate(d.get("cameras", [])[:2]):
            c = p.cameras[i]
            video = p._abs(cd.get("video", ""))
            if video and not os.path.isfile(video) and cd.get("video_abs") and os.path.isfile(cd["video_abs"]):
                video = cd["video_abs"]
            c.video = video
            for k in ("record_rate_hz", "fps", "frame_count", "width", "height"):
                setattr(c, k, cd.get(k, getattr(c, k)))
        if d.get("calibration"):
            p.calibration = StereoCalibration.from_dict(d["calibration"])
        if d.get("scale_calibration"):
            p.scale_calibration = ScaleCalibration.from_dict(d["scale_calibration"])
        p.output_frame = OutputFrame.from_dict(d.get("output_frame"))
        for pd in d.get("points", []):
            pt = Point(name=pd["name"], color=pd.get("color", "#4cc9f0"))
            for k, v in (pd.get("cams") or {}).items():
                pt.cams[int(k)] = PointCam(**{kk: vv for kk, vv in v.items() if kk in PointCam.__dataclass_fields__})
            p.points.append(pt)
        p.marker_diameter_px = float(d.get("marker_diameter_px", 45.0))
        p.search_factor = float(d.get("search_factor", 0.4))
        p.params = TrackParams.from_dict(d.get("params") or {})
        pc = d.get("per_camera_params")
        p.per_camera_params = {int(k): TrackParams.from_dict(v) for k, v in pc.items()} if pc else None
        p.search_override_px = {int(k): float(v) for k, v in (d.get("search_override_px") or {}).items()}
        p.run_settings = RunSettings.from_dict(d.get("run_settings"))
        p.start_frame = int(d.get("start_frame", 0) or 0)
        p.end_frame = d.get("end_frame")
        p.runs = [p._abs(r) for r in d.get("runs", [])]
        p.notes = d.get("notes", "")
        p.dirty = False
        return p

    def missing_videos(self) -> list[int]:
        return [c.camera for c in self.active_cameras if c.video and not os.path.isfile(c.video)]

    # -- MATLAB import -------------------------------------------------------------
    @classmethod
    def from_matlab_configs(cls, cfg_dicts: list[dict], calibration_path: str | None = None,
                            cfg_paths: list[str] | None = None, project_path: str = "") -> "Project":
        """A project from TMConfig_CamN.mat contents (or results.config(c))."""
        from .overlays import point_color
        p = cls(path=project_path, name=os.path.splitext(os.path.basename(project_path))[0] if project_path else "Imported")
        cfg_dicts = sorted(cfg_dicts, key=lambda c: c["camera"])
        p.single_camera = len(cfg_dicts) == 1
        names = cfg_dicts[0]["pointNames"]
        for i, n in enumerate(names):
            p.points.append(Point(name=n, color=point_color(i)))
        for j, c in enumerate(cfg_dicts):
            cam = c["camera"]
            setup = p.cameras[cam - 1]
            video = c["videoPath"]
            if cfg_paths:
                # As resolveVideo (the folder containing TMSetup), and further up.
                video = resolve_moved(video, [os.path.dirname(cfg_paths[min(j, len(cfg_paths) - 1)])])
            setup.video = video
            setup.record_rate_hz = c["recordRateHz"]
            if os.path.isfile(video):
                from .video import probe
                info = probe(video)
                setup.fps, setup.frame_count, setup.width, setup.height = info.fps, info.frame_count, info.width, info.height
            for i, pt in enumerate(p.points):
                ftp = c["featureTemplatePx"][i] if i < len(c["featureTemplatePx"]) else np.nan
                pt.cams[cam] = PointCam(xy=[float(v) for v in c["initialXY"][i]], type=c["pointType"][i],
                                        size_px=float(c["sizePx"][i]),
                                        feature_template_px=None if not np.isfinite(ftp) else int(ftp),
                                        disc_ncc=float(c["discFitNCC"][i]) if i < len(c["discFitNCC"]) else None)
            tp = TrackParams.from_dict(c["params"])
            p.search_override_px[cam] = tp.searchHalfPx
            if j == 0:
                p.params = tp
            elif TrackParams.from_dict({**c["params"], "searchHalfPx": p.params.searchHalfPx}) != p.params:
                p.per_camera_params = {cfg_dicts[0]["camera"]: p.params, cam: tp}
        sizes = [pc.size_px for pt in p.points for pc in pt.cams.values() if pc.size_px]
        if sizes:
            p.marker_diameter_px = float(np.median(sizes))
        if calibration_path and cfg_paths:
            calibration_path = resolve_moved(calibration_path, [os.path.dirname(f) for f in cfg_paths])
        if calibration_path and os.path.isfile(calibration_path):
            p.calibration = StereoCalibration.load(calibration_path)
        return p


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
