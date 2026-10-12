"""Video access, frame-exact. Frames are BGR uint8 arrays (OpenCV order).

Decoding uses PyAV (FFmpeg). Every frame is identified by its presentation
timestamp from a packet index built once per file (about 0.2 s for 2000
frames, no decoding), so random access is exact: seek to the keyframe at or
before the frame, then decode forward to that timestamp. OpenCV's frame seek
is not used: on the lab's H.264 files it landed on a neighbouring frame in
27 of 60 random seeks, and its reported timestamps were wrong too. The pixels
are byte-identical to OpenCV's sequential decoding (same FFmpeg decoder and
BGR conversion), so results match earlier runs exactly.
"""
from __future__ import annotations

import os
import threading
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field

import av
import numpy as np

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg")
VIDEO_FILTER = "Video files (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.mpg *.mpeg)"


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int          # exact (from the packet index)
    codec: str

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


@dataclass
class FrameIndex:
    """Presentation timestamps of every frame, in display order, and the frame
    numbers of the keyframes. seekable is False when the container has no
    timestamps (then random access decodes from the start)."""
    pts: list[int]
    keyframes: list[int]
    seekable: bool
    lookup: dict = field(default_factory=dict)

    def __post_init__(self):
        self.lookup = {p: i for i, p in enumerate(self.pts)}

    def __len__(self):
        return len(self.pts)

    def keyframe_before(self, k: int) -> int:
        i = bisect_right(self.keyframes, k) - 1
        return self.keyframes[i] if i >= 0 else 0


_index_cache: dict[tuple, FrameIndex] = {}
_index_lock = threading.Lock()


def _open(path: str, threads: bool = True):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    try:
        c = av.open(path)
    except av.FFmpegError as e:
        raise IOError(f"Cannot open video: {path} ({e})") from e
    if not c.streams.video:
        c.close()
        raise IOError(f"No video stream in {path}")
    s = c.streams.video[0]
    if threads:
        s.thread_type = "AUTO"
    return c, s


def frame_index(path: str) -> FrameIndex:
    """Packet index of a video (cached per file, size and modification time)."""
    st = os.stat(path)
    key = (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)
    with _index_lock:
        if key in _index_cache:
            return _index_cache[key]
    c, s = _open(path, threads=False)
    try:
        pk = [(p.pts, p.is_keyframe) for p in c.demux(s) if p.size > 0]
    finally:
        c.close()
    if pk and all(p is not None for p, _ in pk):
        order = sorted(range(len(pk)), key=lambda i: pk[i][0])
        pts = [pk[i][0] for i in order]
        pos = {p: j for j, p in enumerate(pts)}
        keys = sorted(pos[p] for p, kf in pk if kf) or [0]
        idx = FrameIndex(pts=pts, keyframes=keys, seekable=True)
    else:
        idx = FrameIndex(pts=list(range(len(pk))), keyframes=[0], seekable=False)
    with _index_lock:
        _index_cache[key] = idx
    return idx


def probe(path: str) -> VideoInfo:
    c, s = _open(path, threads=False)
    try:
        cc = s.codec_context
        rate = s.average_rate or s.guessed_rate or 0
        info = VideoInfo(path=path, width=int(cc.width), height=int(cc.height), fps=float(rate) if rate else 0.0,
                         frame_count=0, codec=cc.name or "?")
    finally:
        c.close()
    info.frame_count = len(frame_index(path))
    return info


def count_frames(path: str) -> int:
    """Exact number of frames."""
    return len(frame_index(path))


def iter_frames(path: str, start: int = 0, stop: int | None = None):
    """Yield (index, frame) in order for frames start..stop-1 (index 0 = first
    frame). Decoding is multithreaded; frames are numbered by timestamp."""
    idx = frame_index(path)
    n = len(idx)
    stop = n if stop is None else min(stop, n)
    if start >= stop:
        return
    c, s = _open(path)
    try:
        if start > 0 and idx.seekable:
            c.seek(idx.pts[idx.keyframe_before(start)], stream=s, backward=True, any_frame=False)
        counter = 0
        for fr in c.decode(s):
            k = idx.lookup.get(fr.pts, counter) if idx.seekable else counter
            counter = k + 1
            if k < start:
                continue
            if k >= stop:
                break
            yield k, fr.to_ndarray(format="bgr24")
    finally:
        c.close()


class FrameSource:
    """Exact random access with a small cache. Moving forward a short way
    decodes on; anything else seeks to the keyframe before the frame and
    decodes forward to its timestamp. Thread-safe."""

    def __init__(self, path: str, cache_size: int = 24):
        self.path = path
        self.index = frame_index(path)
        self.info = probe(path)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self._c = None
        self._s = None
        self._dec = None
        self._next = None          # index of the frame the decoder yields next (None = unknown)

    @property
    def frame_count(self) -> int:
        return len(self.index)

    def close(self):
        with self._lock:
            self._reset()

    def _reset(self):
        if self._c is not None:
            try:
                self._c.close()
            except Exception:  # noqa: BLE001
                pass
        self._c = self._s = self._dec = None
        self._next = None

    def _put(self, k, frame):
        self._cache[k] = frame
        self._cache.move_to_end(k)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _start_at(self, k: int):
        """Position the decoder so it yields the keyframe at or before k."""
        if self._c is None:
            self._c, self._s = _open(self.path)
        kf = self.index.keyframe_before(k) if self.index.seekable else 0
        if self.index.seekable:
            self._c.seek(self.index.pts[kf], stream=self._s, backward=True, any_frame=False)
        else:
            self._reset()
            self._c, self._s = _open(self.path)
        self._dec = self._c.decode(self._s)
        self._next = None

    def get(self, k: int) -> np.ndarray | None:
        """Frame k (0-based), or None if out of range."""
        if k < 0 or k >= len(self.index):
            return None
        with self._lock:
            if k in self._cache:
                self._cache.move_to_end(k)
                return self._cache[k]
            kf = self.index.keyframe_before(k) if self.index.seekable else 0
            forward_ok = self._dec is not None and self._next is not None and kf <= self._next <= k
            if not forward_ok:
                self._start_at(k)
            target = self.index.pts[k]
            counter = self._next if self._next is not None else kf
            for fr in self._dec:
                j = self.index.lookup.get(fr.pts, counter) if self.index.seekable else counter
                counter = j + 1
                self._next = j + 1
                if j < k - self._cache_size // 2 and j != kf:
                    continue                    # far before the target: don't convert (the ones just before
                                                # are kept, so stepping backwards is cheap)
                img = fr.to_ndarray(format="bgr24")
                if j == k or (self.index.seekable and fr.pts == target):
                    self._put(k, img)
                    return img
                if j < k:
                    self._put(j, img)
                else:                           # overshot (missing timestamp): start again
                    break
            self._dec = None
            self._next = None
            return None

    def read_block(self, start: int, stop: int):
        for k in range(start, stop):
            f = self.get(k)
            if f is None:
                return
            yield k, f
