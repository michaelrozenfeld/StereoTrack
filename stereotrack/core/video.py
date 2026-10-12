"""Video access: sequential reading for tracking, accurate random access for
the interactive views. Frames are BGR uint8 arrays (OpenCV order)."""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg")
VIDEO_FILTER = "Video files (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.mpg *.mpeg)"


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int          # reported by the container; may be off by one
    codec: str

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def probe(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    try:
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = fourcc.to_bytes(4, "little").decode("ascii", "replace").strip("\x00") if fourcc else "?"
        return VideoInfo(path=path, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                         frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), codec=codec)
    finally:
        cap.release()


def count_frames(path: str) -> int:
    """Exact number of decodable frames (reads the whole file, without decoding to RGB)."""
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def iter_frames(path: str, start: int = 0, stop: int | None = None):
    """Yield (index, frame) sequentially, index 0 = first frame."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    try:
        k = 0
        # Skip by grabbing: exact, and cheaper than decoding to RGB.
        while k < start and cap.grab():
            k += 1
        while stop is None or k < stop:
            ok, frame = cap.read()
            if not ok:
                break
            yield k, frame
            k += 1
    finally:
        cap.release()


class FrameSource:
    """Random access with a small cache. Seeks are verified: OpenCV's frame
    seek on long-GOP mp4 files is usually exact, but when the position it
    reports disagrees, the frame is reached by decoding forward instead."""

    def __init__(self, path: str, cache_size: int = 48):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        self.path = path
        self.info = probe(path)
        self._cap = cv2.VideoCapture(path)
        self._next = 0                 # index of the frame the next read() returns
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    @property
    def frame_count(self) -> int:
        return self.info.frame_count

    def close(self):
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def _read_next(self):
        ok, frame = self._cap.read()
        if not ok:
            return None
        k = self._next
        self._next += 1
        self._put(k, frame)
        return frame

    def _put(self, k, frame):
        self._cache[k] = frame
        self._cache.move_to_end(k)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def get(self, k: int) -> np.ndarray | None:
        """Frame k (0-based), or None past the end."""
        with self._lock:
            if k in self._cache:
                self._cache.move_to_end(k)
                return self._cache[k]
            if self._cap is None:
                self._cap = cv2.VideoCapture(self.path)
                self._next = 0
            if not (self._next <= k <= self._next + 30):
                self._seek(k)
            frame = None
            while self._next <= k:
                frame = self._read_next()
                if frame is None:
                    return None
            return frame

    def _seek(self, k: int):
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        pos = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        if pos == k:
            self._next = k
            return
        # Fallback: restart and decode forward from the beginning.
        self._cap.release()
        self._cap = cv2.VideoCapture(self.path)
        self._next = 0
        while self._next < k and self._cap.grab():
            self._next += 1

    def read_block(self, start: int, stop: int):
        """Frames start..stop-1 in order (sequential after one seek)."""
        for k in range(start, stop):
            f = self.get(k)
            if f is None:
                return
            yield k, f
