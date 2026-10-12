"""2D scale calibration: two points picked on the image and the real distance
between them give a scale (units per pixel) that converts pixel motion to
real units. Valid only for motion in the plane where the distance was
measured, with the camera position, zoom and focus unchanged."""
from __future__ import annotations

import datetime as _dt
import json
import math
from dataclasses import dataclass, field

import numpy as np

FORMAT = "StereoTrack 2D scale calibration"
UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "µm": 0.001, "in": 25.4}   # value in mm


@dataclass
class ScaleCalibration:
    p1: list[float]                       # MATLAB pixel coordinates (top-left pixel centre = 1, 1)
    p2: list[float]
    distance: float                       # real distance between p1 and p2
    units: str = "mm"
    image_size: tuple[int, int] | None = None   # (rows, cols) of the image it was made on
    video: str = ""
    frame: int = 0
    created: str = field(default_factory=lambda: _dt.datetime.now().isoformat(timespec="seconds"))
    source: str = ""                      # file it was saved to / loaded from
    notes: str = ""

    @property
    def pixel_distance(self) -> float:
        return float(math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]))

    @property
    def units_per_px(self) -> float:
        d = self.pixel_distance
        return self.distance / d if d > 0 else float("nan")

    @property
    def px_per_unit(self) -> float:
        return 1.0 / self.units_per_px

    @property
    def click_error_pct(self) -> float:
        """Scale error caused by a 1 px error in one of the two clicks."""
        d = self.pixel_distance
        return 100.0 / d if d > 0 else float("inf")

    def to_units(self, px) -> np.ndarray:
        return np.asarray(px, float) * self.units_per_px

    def matches_video(self, width: int, height: int) -> bool:
        return self.image_size is None or (self.image_size[1], self.image_size[0]) == (width, height)

    def describe(self) -> str:
        return (f"{self.units_per_px:.6g} {self.units}/px  ({self.px_per_unit:.4f} px/{self.units}) from "
                f"{self.distance:g} {self.units} over {self.pixel_distance:.2f} px")

    # -- persistence -------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": 1, "p1": list(map(float, self.p1)), "p2": list(map(float, self.p2)),
                "distance": float(self.distance), "units": self.units,
                "image_size": list(self.image_size) if self.image_size else None, "video": self.video,
                "frame": int(self.frame), "created": self.created, "source": self.source, "notes": self.notes,
                "units_per_px": self.units_per_px, "pixel_distance": self.pixel_distance,
                "pixel_convention": "matlab (top-left pixel centre = 1,1)"}

    @classmethod
    def from_dict(cls, d: dict) -> "ScaleCalibration":
        if d.get("format") not in (None, FORMAT):
            raise ValueError("Not a 2D scale calibration file (this looks like a "
                             f"'{d.get('format')}' file; stereo calibrations are for two cameras).")
        if "p1" not in d or "distance" not in d:
            raise ValueError("Not a 2D scale calibration file.")
        size = d.get("image_size")
        return cls(p1=[float(v) for v in d["p1"]], p2=[float(v) for v in d["p2"]], distance=float(d["distance"]),
                   units=d.get("units", "mm"), image_size=tuple(int(v) for v in size) if size else None,
                   video=d.get("video", ""), frame=int(d.get("frame", 0)), created=d.get("created", ""),
                   source=d.get("source", ""), notes=d.get("notes", ""))

    def save(self, path: str):
        self.source = path
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ScaleCalibration":
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("This is not a 2D scale calibration file. Stereo calibration files (such as MATLAB .mat "
                             "files) are for two cameras; for one camera, calibrate with two points or load a 2D "
                             "calibration .json saved by StereoTrack.") from None
        cal = cls.from_dict(d)
        cal.source = path
        return cal
