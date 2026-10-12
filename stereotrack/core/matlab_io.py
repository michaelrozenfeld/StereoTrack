"""Reading the lab's MATLAB files: TMConfig_CamN.mat, TMResults.mat and
calibration MAT files holding a stereoParameters object.

MATLAB objects (stereoParameters, string, datetime) are stored as MCOS
opaque data that scipy cannot read; the mat-io package decodes them. A
stereoParameters object is saved through its saveobj method, so its data sits
in the 'any' struct of the decoded object.
"""
from __future__ import annotations

import numpy as np


def _load(path: str) -> dict:
    import matio
    return matio.load_from_mat(path)


def unwrap(x):
    """Strip MATLAB's 1x1 cell/struct/array wrapping."""
    while isinstance(x, np.ndarray) and x.dtype == object and x.size == 1:
        x = x.flat[0]
    return x


def field(s, name, default=None):
    """Field of a 1x1 MATLAB struct (numpy structured array or dict)."""
    s = unwrap(s)
    if isinstance(s, dict):
        return s.get(name, default)
    if isinstance(s, np.ndarray) and s.dtype.names and name in s.dtype.names:
        return unwrap(s[name].flat[0]) if s.size else default
    return default


def to_str(x) -> str:
    x = unwrap(x)
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return ""
        return str(x.flat[0]) if x.size == 1 else "".join(str(v) for v in x.ravel())
    return str(x)


def to_strlist(x) -> list[str]:
    x = unwrap(x)
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    arr = np.asarray(x)
    if arr.dtype == object:
        return [to_str(v) for v in arr.ravel()]
    if arr.dtype.kind == "U" and arr.ndim >= 2 and arr.shape[0] == 1 and arr.dtype.itemsize == 4:
        # char matrix of single characters
        return ["".join(arr.ravel())]
    return [str(v) for v in arr.ravel()]


def to_float(x, default=np.nan) -> float:
    x = unwrap(x)
    try:
        a = np.asarray(x, dtype=float)
        return float(a.ravel()[0]) if a.size else default
    except (TypeError, ValueError):
        return default


def to_array(x, dtype=float) -> np.ndarray:
    x = unwrap(x)
    if x is None:
        return np.zeros(0, dtype)
    return np.asarray(x, dtype=dtype)


def struct_list(s) -> list:
    """Elements of a MATLAB struct array as a list of 1x1 structs."""
    s = unwrap(s) if not (isinstance(s, np.ndarray) and s.dtype.names and s.size > 1) else s
    if isinstance(s, np.ndarray) and s.dtype.names:
        return [s.ravel()[i:i + 1] for i in range(s.size)]
    return [s]


def cell_list(c) -> list:
    if isinstance(c, np.ndarray) and c.dtype == object:
        return [unwrap(v) for v in c.ravel()]
    return [c]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def _obj_props(o):
    """Saved data of a MATLAB object decoded by mat-io (the saveobj struct)."""
    props = getattr(o, "properties", None)
    if isinstance(props, dict):
        anyp = props.get("any")
        if anyp is not None:
            return anyp
        return props
    return o


def find_stereo_params(path: str, variable: str | None = None):
    """(name, decoded stereoParameters object) of the first stereoParameters
    variable in a MAT file. Raises ValueError if there is none."""
    d = _load(path)
    names = [k for k in d if not k.startswith("__")]
    if variable:
        names = [variable] + [n for n in names if n != variable]
    for n in names:
        v = unwrap(d.get(n))
        if getattr(v, "classname", "") == "stereoParameters":
            return n, v
    for n in names:
        v = unwrap(d.get(n))
        # A plain struct saved by the export helper script
        if isinstance(v, np.ndarray) and v.dtype.names and "K1" in v.dtype.names:
            return n, v
    raise ValueError("No stereoParameters variable in " + path)


def _camera_from_matlab(cp) -> dict:
    a = _obj_props(cp)
    K = to_array(field(a, "K"))
    if K.size != 9:
        intr = to_array(field(a, "IntrinsicMatrix"))
        K = intr.T if intr.size == 9 else np.eye(3)
    radial = to_array(field(a, "RadialDistortion")).ravel()
    tang = to_array(field(a, "TangentialDistortion")).ravel()
    size = to_array(field(a, "ImageSize")).ravel()
    units = to_str(field(a, "WorldUnits")) or "mm"
    rep = to_array(field(a, "ReprojectionErrors"))
    mre = float(np.nanmean(np.sqrt(np.sum(rep ** 2, axis=1)))) if rep.ndim == 3 and rep.size else float("nan")
    return {"K": K.reshape(3, 3).tolist(), "radial": radial.tolist(),
            "tangential": (tang if tang.size == 2 else np.zeros(2)).tolist(),
            "image_size": [int(size[0]), int(size[1])] if size.size >= 2 else None,
            "units": units, "mean_reprojection_error": mre}


def load_stereo_params_dict(path: str, variable: str | None = None) -> dict:
    """Calibration as a plain dict (see calibration.StereoCalibration.from_dict)."""
    name, sp = find_stereo_params(path, variable)
    if isinstance(sp, np.ndarray):   # exported plain struct
        return {
            "camera1": {"K": to_array(field(sp, "K1")).tolist(), "radial": to_array(field(sp, "radial1")).ravel().tolist(),
                        "tangential": to_array(field(sp, "tangential1")).ravel().tolist(),
                        "image_size": to_array(field(sp, "imageSize1")).ravel().astype(int).tolist(),
                        "units": to_str(field(sp, "units")) or "mm"},
            "camera2": {"K": to_array(field(sp, "K2")).tolist(), "radial": to_array(field(sp, "radial2")).ravel().tolist(),
                        "tangential": to_array(field(sp, "tangential2")).ravel().tolist(),
                        "image_size": to_array(field(sp, "imageSize2")).ravel().astype(int).tolist(),
                        "units": to_str(field(sp, "units")) or "mm"},
            "R_matlab": to_array(field(sp, "RotationOfCamera2")).tolist(),
            "T_matlab": to_array(field(sp, "TranslationOfCamera2")).ravel().tolist(),
            "units": to_str(field(sp, "units")) or "mm",
            "source": path, "variable": name,
        }
    a = _obj_props(sp)
    c1 = _camera_from_matlab(field(a, "CameraParameters1"))
    c2 = _camera_from_matlab(field(a, "CameraParameters2"))
    R = to_array(field(a, "RotationOfCamera2"))
    T = to_array(field(a, "TranslationOfCamera2")).ravel()
    if R.size != 9:
        pose = _obj_props(field(a, "PoseCamera2"))
        R = to_array(field(pose, "R")).T
        T = to_array(field(pose, "Translation")).ravel()
    return {"camera1": c1, "camera2": c2, "R_matlab": R.reshape(3, 3).tolist(), "T_matlab": T.tolist(),
            "units": c1.get("units", "mm"), "source": path, "variable": name}


# ---------------------------------------------------------------------------
# TMConfig / TMResults
# ---------------------------------------------------------------------------

def config_from_struct(cfg) -> dict:
    """A MATLAB cfg struct (TMConfig_CamN.mat or results.config(c)) as a dict."""
    p = field(cfg, "params")
    params = {
        "searchHalfPx": to_float(field(p, "searchHalfPx")),
        "nccMin": to_float(field(p, "nccMin")),
        "marginMin": to_float(field(p, "marginMin")),
        "maxCoast": int(to_float(field(p, "maxCoast"))),
        "updateMode": to_str(field(p, "updateMode")) or "Anchored",
        "subpixel": to_str(field(p, "subpixel")) or "Gaussian",
        "templatePad": to_float(field(p, "templatePad")),
        "scaleStep": to_float(field(p, "scaleStep")),
        "updateNccMin": to_float(field(p, "updateNccMin"), 0.9),
    }
    tpls = [np.asarray(t, dtype=np.float32) for t in cell_list(field(cfg, "templates"))]
    return {
        "videoPath": to_str(field(cfg, "videoPath")),
        "camera": int(to_float(field(cfg, "camera"), 1)),
        "recordRateHz": to_float(field(cfg, "recordRateHz")),
        "pointNames": to_strlist(field(cfg, "pointNames")),
        "pointType": to_strlist(field(cfg, "pointType")),
        "sizePx": to_array(field(cfg, "sizePx")).ravel(),
        "featureTemplatePx": to_array(field(cfg, "featureTemplatePx")).ravel(),
        "discFitNCC": to_array(field(cfg, "discFitNCC")).ravel(),
        "initialXY": to_array(field(cfg, "initialXY")).reshape(-1, 2),
        "anchors": to_array(field(cfg, "anchors")).reshape(-1, 2),
        "templates": tpls,
        "params": params,
    }


def load_tmconfig(path: str) -> dict:
    d = _load(path)
    return config_from_struct(d["cfg"])


def load_tmresults(path: str) -> dict:
    """TMResults.mat as plain Python/numpy data."""
    d = _load(path)
    r = d["results"]
    cams = []
    for c in unwrap_struct_array(r, "cam"):
        cam = {}
        for k in ("X", "Y", "predX", "predY", "searchHalfPx", "peakNCC", "peakMargin", "predictionErrorPx",
                  "originalTemplateScale", "Xf", "Yf"):
            v = field(c, k)
            if v is not None:
                cam[k] = np.asarray(v, dtype=float)
        for k in ("templateSource", "flag"):
            v = field(c, k)
            if v is not None:
                cam[k] = np.asarray(v, dtype=np.uint8)
        v = field(c, "interpolated")
        if v is not None:
            cam["interpolated"] = np.asarray(v, dtype=bool)
        v = field(c, "templateBox")
        if v is not None:
            cam["templateBox"] = np.asarray(v, dtype=float)
        cam["nFrames"] = int(to_float(field(c, "nFrames")))
        cams.append(cam)
    params = field(r, "params")
    out = {
        "pointNames": to_strlist(field(r, "pointNames")),
        "cam": cams,
        "epipolarPx": to_array(field(r, "epipolarPx")),
        "reprojectionPx": to_array(field(r, "reprojectionPx")),
        "params": {
            "maxGap": int(to_float(field(params, "maxGap"), 5)),
            "epiThresholdPx": to_float(field(params, "epiThresholdPx"), 5),
            "reprojThresholdPx": to_float(field(params, "reprojThresholdPx"), 2),
            "exportTracks": to_str(field(params, "exportTracks")) or "Raw",
        },
        "config": [config_from_struct(c) for c in unwrap_struct_array(r, "config")],
        "calibrationFile": to_str(field(r, "calibrationFile")),
        "warnings": to_strlist(field(r, "warnings")),
    }
    return out


def unwrap_struct_array(s, name) -> list:
    """Elements of the struct-array field `name` of a 1x1 struct."""
    s = unwrap(s)
    v = s[name].flat[0] if isinstance(s, np.ndarray) and s.dtype.names else s.get(name)
    while isinstance(v, np.ndarray) and v.dtype == object and v.size == 1 and not (
            isinstance(v.flat[0], np.ndarray) and v.flat[0].dtype.names is None):
        v = v.flat[0]
    if isinstance(v, np.ndarray) and v.dtype.names:
        return [v.ravel()[i:i + 1] for i in range(v.size)]
    return [v]
