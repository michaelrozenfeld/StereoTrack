"""Overlay videos (TM_Step2 writeTrackingVideo / writeFlaggedVideo, TM_Step3
writeOverlayVideo) and the drawing helpers the GUI shares."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from .tracker import FLAG_NAMES

# BGR colours
CYAN, GREEN, RED, YELLOW, WHITE, BLACK, MAGENTA = (255, 255, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255), \
    (255, 255, 255), (0, 0, 0), (255, 0, 255)

POINT_COLORS = ["#4cc9f0", "#f72585", "#b5e48c", "#ffd166", "#ff9f1c", "#9b5de5", "#00f5d4", "#f15bb5",
                "#90be6d", "#e76f51", "#43aa8b", "#f9c74f"]


def point_color(i: int) -> str:
    return POINT_COLORS[i % len(POINT_COLORS)]


def hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


VIDEO_QUALITY = {"compact": "Compact (MPEG-4, small files)", "h264": "High (H.264, plays everywhere, ~20x larger)"}
DEFAULT_VIDEO_QUALITY = "compact"


class VideoWriter:
    """quality 'compact': MPEG-4 Part 2 through FFmpeg (about 37 dB PSNR, ~13 kB
    per 1080p frame). 'h264': H.264 through Windows Media Foundation (about
    41 dB, ~250 kB per frame, plays in browsers and PowerPoint). Each falls back
    to the other when unavailable."""

    quality = DEFAULT_VIDEO_QUALITY   # set by the pipeline from the run settings

    def __init__(self, path: str, fps: float, size: tuple[int, int], quality: str | None = None):
        self.path = path
        self.size = size
        self._w = None
        q = quality or VideoWriter.quality
        h264 = ([(cv2.CAP_MSMF, "H264")] if sys.platform == "win32" else []) + [(cv2.CAP_FFMPEG, "avc1")]
        mp4v = [(cv2.CAP_FFMPEG, "mp4v")]
        attempts = h264 + mp4v if q == "h264" else mp4v + h264
        for api, cc in attempts:
            try:
                w = cv2.VideoWriter(path, api, cv2.VideoWriter_fourcc(*cc), float(fps), size)
            except cv2.error:
                continue
            if w.isOpened():
                self._w = w
                self.codec = cc
                break
        if self._w is None:
            raise IOError(f"Cannot write video {path} (path too long, folder not writable, or no encoder)")

    def write(self, frame: np.ndarray):
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            frame = cv2.resize(frame, self.size)
        self._w.write(frame)

    def close(self):
        if self._w is not None:
            self._w.release()
            self._w = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _pt(xy):
    """MATLAB pixel (1-based centre) -> OpenCV pixel coordinates, with 4 bits of sub-pixel shift."""
    return int(round((xy[0] - 1) * 16)), int(round((xy[1] - 1) * 16))


def draw_text(img, xy, text, color=WHITE, scale=0.6, thickness=1, box=True, box_alpha=0.6):
    """Text with a translucent black box, top-left at xy (OpenCV pixels)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = str(text).split("\n")
    (w, h), base = cv2.getTextSize("Ag", font, scale, thickness)
    x, y = int(xy[0]), int(xy[1])
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, font, scale, thickness)
        yy = y + i * (h + base + 6)
        if box:
            x0, y0, x1, y1 = max(x - 3, 0), max(yy - 3, 0), min(x + tw + 3, img.shape[1] - 1), min(yy + h + base + 3, img.shape[0] - 1)
            if x1 > x0 and y1 > y0:
                roi = img[y0:y1, x0:x1]
                roi[:] = (roi * (1 - box_alpha)).astype(img.dtype)
        cv2.putText(img, line, (x, yy + h), font, scale, color, thickness, cv2.LINE_AA)
    return img


def draw_rect(img, box_xywh, color, thickness=2):
    """Rectangle [x y w h] given in MATLAB outer-edge coordinates."""
    x, y, w, h = box_xywh
    p0 = (int(round((x - 0.5) * 16)), int(round((y - 0.5) * 16)))
    p1 = (int(round((x - 0.5 + w) * 16)), int(round((y - 0.5 + h) * 16)))
    cv2.rectangle(img, p0, p1, color, thickness, cv2.LINE_AA, shift=4)


def draw_plus(img, xy, color, size=6, thickness=2):
    x, y = _pt(xy)
    s = size * 16
    cv2.line(img, (x - s, y), (x + s, y), color, thickness, cv2.LINE_AA, shift=4)
    cv2.line(img, (x, y - s), (x, y + s), color, thickness, cv2.LINE_AA, shift=4)


def draw_x(img, xy, color, size=10, thickness=2):
    x, y = _pt(xy)
    s = size * 16
    cv2.line(img, (x - s, y - s), (x + s, y + s), color, thickness, cv2.LINE_AA, shift=4)
    cv2.line(img, (x - s, y + s), (x + s, y - s), color, thickness, cv2.LINE_AA, shift=4)


def draw_circle(img, xy, r, color, thickness=2):
    cv2.circle(img, _pt(xy), int(round(r * 16)), color, thickness, cv2.LINE_AA, shift=4)


def draw_line(img, a, b, color, thickness=2):
    cv2.line(img, _pt(a), _pt(b), color, thickness, cv2.LINE_AA, shift=4)


def annotate_tracking(img, cam_result, k: int, names, label_prefix=""):
    """Tracking overlay of frame k: each tracked point's matched template box
    (cyan) and position (green +); a point without a position is a red x at
    its prediction, with the reason."""
    X, Y = cam_result.X[k], cam_result.Y[k]
    for m, name in enumerate(names):
        if np.isfinite(X[m]):
            b = cam_result.templateBox[k, m]
            draw_rect(img, b, CYAN, 2)
            draw_plus(img, (X[m], Y[m]), GREEN, 6, 2)
            draw_text(img, (b[0] - 1, max(b[1] - 26, 0)), name, CYAN, 0.6, 1)
        else:
            p = (cam_result.predX[k, m], cam_result.predY[k, m])
            if np.isfinite(p[0]):
                draw_x(img, p, RED, 10, 2)
                draw_text(img, (p[0] + 12, p[1] - 12), f"{name}: {FLAG_NAMES[cam_result.flag[k, m]]}", RED, 0.6, 1)
    draw_text(img, (10, 10), f"{label_prefix}Cam{cam_result.camera}  frame {k}", WHITE, 1.0, 2)
    return img


def write_tracking_video(path, video_path, cam_result, names, progress=None, cancel=None):
    """Full-length overlay video of one camera (every frame, full resolution)."""
    from .video import iter_frames, probe
    info = probe(video_path)
    with VideoWriter(path, info.fps or 30.0, (info.width, info.height)) as vw:
        for k, img in iter_frames(video_path, 0, cam_result.n_frames):
            if cancel is not None and cancel.is_set():
                return
            vw.write(annotate_tracking(img, cam_result, k, names))
            if progress and k % 50 == 0:
                progress(k / max(cam_result.n_frames, 1), f"Camera {cam_result.camera} tracking video: frame {k} of {cam_result.n_frames}")


def write_flagged_video(path, results, keep: np.ndarray, progress=None, cancel=None):
    """Side-by-side Cam1 | Cam2 video of the kept frames (0-based indices) with
    each point's search window (yellow), position and label, and the reason
    it is flagged. Single camera: one tile."""
    from .video import iter_frames
    names = results.point_names
    keep = np.asarray(keep, int)
    if keep.size == 0:
        return
    is_keep = np.zeros(int(keep.max()) + 1, bool)
    is_keep[keep] = True
    iters = [iter_frames(c.video_path, 0, None) for c in results.cams]
    vw = None
    try:
        for k in range(int(keep.max()) + 1):
            if cancel is not None and cancel.is_set():
                return
            tiles = []
            for ci, c in enumerate(results.cams):
                item = next(iters[ci], None)
                I = item[1] if item is not None else None
                if not is_keep[k]:
                    continue
                if I is None:
                    I = np.zeros((1080, 1920, 3), np.uint8)
                if k < c.n_frames:
                    status = [f"Cam{c.camera}  frame {k}"]
                    for m, name in enumerate(names):
                        note = FLAG_NAMES[c.flag[k, m]] if c.flag[k, m] > 0 else ""
                        if results.epipolarFlag is not None and k < results.epipolarFlag.shape[0] and results.epipolarFlag[k, m]:
                            note = (note + " epipolar").strip()
                        if results.reprojectionFlag is not None and k < results.reprojectionFlag.shape[0] and results.reprojectionFlag[k, m]:
                            note = (note + " reprojection").strip()
                        colour = RED if note else GREEN
                        r = c.searchHalfPx[k, m]
                        pr = (c.predX[k, m], c.predY[k, m])
                        if np.isfinite(r) and np.isfinite(pr[0]):
                            draw_rect(I, (pr[0] - r + 0.5, pr[1] - r + 0.5, 2 * r, 2 * r), YELLOW, 2)
                        p = (c.X[k, m], c.Y[k, m])
                        if np.isnan(p[0]):
                            p = pr
                        else:
                            draw_circle(I, p, 6, colour, 3)
                        if np.isfinite(p[0]):
                            rr = r if np.isfinite(r) else 20
                            draw_text(I, (p[0] + rr + 4, p[1] - rr - 30), name, colour, 1.0, 2, box_alpha=0.4)
                        if note:
                            status.append(f"{name}: {note}")
                else:
                    status = [f"Cam{c.camera}  frame {k}  (past end of video)"]
                draw_text(I, (10, 10), "\n".join(status), WHITE, 1.2, 2)
                scale = 540 / I.shape[0]
                tiles.append(cv2.resize(I, (2 * round(I.shape[1] * scale / 2), 540), interpolation=cv2.INTER_AREA))
            if is_keep[k]:
                frame = np.hstack(tiles)
                if vw is None:
                    vw = VideoWriter(path, 10, (frame.shape[1], frame.shape[0]))
                vw.write(frame)
                if progress:
                    progress(k / max(keep.max(), 1), f"Flagged-segment video: frame {k}")
    finally:
        if vw is not None:
            vw.close()


def long_path_warning(path: str) -> str | None:
    if sys.platform == "win32" and len(os.path.abspath(path)) > 250:
        return (f"The output path is {len(os.path.abspath(path))} characters long; Windows limits paths to 260, "
                "so videos may fail to write. Move the project to a shorter folder.")
    return None
