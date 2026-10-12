"""Background work: a generic task thread, and the live tracking preview."""
from __future__ import annotations

import logging
import threading
import traceback

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from stereotrack.core.tracker import CameraConfig, initial_state, make_templates, track_frame
from stereotrack.core.video import FrameSource

log = logging.getLogger("stereotrack")


_live_tasks: set = set()
"""Every running Task, kept alive until Qt reports the thread has finished.
Destroying a QThread object while its thread still runs makes Qt abort the
whole process (qFatal "QThread: Destroyed while thread is still running",
exit code 0xC0000409); that happened when a page dropped its last reference
in the 'succeeded' slot, which runs a moment before the thread really ends."""


class Task(QThread):
    """Runs fn(progress, cancel) in a thread. progress(fraction, message).
    Callers may drop their reference at any time (see _live_tasks)."""

    progressed = Signal(float, str)
    succeeded = Signal(object)
    failed = Signal(str, str)        # message, traceback

    def __init__(self, fn, parent=None, name: str = ""):
        super().__init__(parent)
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "task")
        self.cancel_event = threading.Event()
        self.finished.connect(self._release)

    def start(self, *a):
        _live_tasks.add(self)
        log.info("task started: %s", self.name)
        super().start(*a)

    def _release(self):
        # 'finished' is emitted from the thread just before it exits; wait()
        # returns as soon as it really has, after which destroying is safe.
        self.wait()
        _live_tasks.discard(self)

    def run(self):
        try:
            res = self.fn(lambda f, m: self.progressed.emit(float(f), str(m)), self.cancel_event)
            if self.cancel_event.is_set():
                log.info("task cancelled: %s", self.name)
                self.failed.emit("Cancelled.", "")
            else:
                log.info("task finished: %s", self.name)
                self.succeeded.emit(res)
        except BaseException as e:  # noqa: BLE001 - reported to the user, never allowed to kill the thread silently
            from stereotrack.core.pipeline import Cancelled
            if isinstance(e, Cancelled):
                log.info("task cancelled: %s", self.name)
                self.failed.emit("Cancelled.", "")
            else:
                tb = traceback.format_exc()
                log.error("task failed: %s\n%s", self.name, tb)
                msg = "Out of memory." if isinstance(e, MemoryError) else (str(e) or e.__class__.__name__)
                self.failed.emit(msg, tb)

    def cancel(self):
        self.cancel_event.set()


def running_tasks() -> list:
    return [t for t in _live_tasks if t.isRunning()]


def stop_all_tasks(timeout_ms: int = 15000) -> bool:
    """Cancel every running task and wait for them (used when quitting).
    Returns False if one did not stop in time."""
    ok = True
    for t in list(_live_tasks):
        t.cancel()
    for t in list(_live_tasks):
        if t.isRunning() and not t.wait(timeout_ms):
            log.warning("task did not stop in time: %s", t.name)
            ok = False
    return ok


CKPT = 25


class PreviewEngine(QObject):
    """Tracks one camera from the start frame up to a requested frame with the
    production tracker, keeping a checkpoint of the tracker state every 25
    frames so scrubbing back and forth is cheap (as TM_Step1's tuning window).

    Runs in its own thread; requests are coalesced (only the latest matters).
    """

    result = Signal(object)          # dict(frame, image, output, X, Y, flags, upto)
    progress = Signal(int, int)      # tracked up to, requested
    error = Signal(str)

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._req = None             # (generation, frame)
        self._gen = 0
        self._stop = False
        self._cfg: CameraConfig | None = None
        self._src: FrameSource | None = None
        self._new = None             # pending (video, cfg, n_frames, generation)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # -- control (GUI thread) -----------------------------------------------------
    def configure(self, video_path: str, cfg: CameraConfig, n_frames: int):
        with self._cond:
            self._gen += 1
            self._new = (video_path, cfg, n_frames, self._gen)
            self._req = None
            self._cond.notify()

    def request(self, frame: int):
        with self._cond:
            self._req = (self._gen, int(frame))
            self._cond.notify()

    def stop(self, timeout: float = 5.0):
        """Stop the worker thread and wait for it, so it never emits signals
        to a page that is being destroyed."""
        with self._cond:
            self._stop = True
            self._cond.notify()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    # -- worker -------------------------------------------------------------------------
    def _loop(self):
        state = None
        while True:
            with self._cond:
                while not self._stop and self._new is None and self._req is None:
                    self._cond.wait()
                if self._stop:
                    if self._src:
                        self._src.close()
                    return
                new, self._new = self._new, None
                req = self._req
                self._req = None
            try:
                if new is not None:
                    state = self._setup(*new)
                    if req is None:
                        continue
                if req is None or state is None or req[0] != state["gen"]:
                    continue
                self._track_to(state, req[1])
            except Exception as e:  # noqa: BLE001
                log.error("preview failed\n%s", traceback.format_exc())
                self.error.emit(f"{e}")

    def _setup(self, video_path, cfg, n_frames, gen):
        if self._src is None or self._src.path != video_path:
            if self._src:
                self._src.close()
            self._src = FrameSource(video_path, cache_size=32)
        frame0 = self._src.get(cfg.start_frame)
        if frame0 is None:
            raise ValueError("Cannot read the start frame.")
        if not make_templates(cfg, frame0):
            raise ValueError("A template leaves the frame or has no contrast; move the point away from the border.")
        M = cfg.M
        return {"gen": gen, "cfg": cfg, "ckpt": [initial_state(cfg)], "n": n_frames,
                "X": np.full((n_frames, M), np.nan), "Y": np.full((n_frames, M), np.nan),
                "flags": np.full((n_frames, M), 255, np.uint8), "upto": cfg.start_frame - 1}

    def _superseded(self, state) -> bool:
        with self._lock:
            return self._new is not None or (self._req is not None and self._req[0] == state["gen"]) or self._stop

    def _track_to(self, state, k):
        cfg = state["cfg"]
        s = cfg.start_frame
        k = int(np.clip(k, s, state["n"] - 1))
        rel = k - s
        j = min(rel // CKPT, len(state["ckpt"]) - 1)
        st = state["ckpt"][j].copy()
        r = CKPT * j                               # next relative frame to track
        last_out, last_img = None, None
        while r <= rel:
            f = s + r
            img = self._src.get(f)
            if img is None:
                break
            st, o = track_frame(st, img, f + 1, cfg, keep_surfaces=(r == rel))
            state["X"][f], state["Y"][f], state["flags"][f] = o.xy[:, 0], o.xy[:, 1], o.flag
            state["upto"] = max(state["upto"], f)
            r += 1
            if r % CKPT == 0 and len(state["ckpt"]) == r // CKPT:
                state["ckpt"].append(st.copy())
            last_out, last_img = o, img
            if r % 10 == 0:
                self.progress.emit(f, k)
                if r <= rel and self._superseded(state):
                    # a newer request: publish where we are and let it take over
                    self.result.emit(self._pack(state, f, img, None))
                    return
        if last_out is not None:
            self.progress.emit(k, k)
            self.result.emit(self._pack(state, s + r - 1, last_img, last_out))

    @staticmethod
    def _pack(state, f, img, out):
        return {"frame": f, "image": img, "output": out, "X": state["X"], "Y": state["Y"], "flags": state["flags"],
                "upto": state["upto"], "cfg": state["cfg"]}
