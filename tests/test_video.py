"""Frame-exact video access (regression test for the OpenCV seek bug: 27 of
60 random OpenCV seeks returned a neighbouring frame on the lab's files)."""
from __future__ import annotations

import hashlib
import os
import random
import time

import cv2
import numpy as np
import pytest

from stereotrack.core.overlays import VideoWriter
from stereotrack.core.video import FrameSource, count_frames, iter_frames

LAB_VIDEO = "S:/LAB/Tracking/Test Videos/cam2video4.mp4"


def _md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _opencv_hashes(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(_md5(f))
    cap.release()
    return out


def _write_synthetic(p: str) -> str:
    """A 240-frame 320x240 video whose frames all differ, with the frame number
    drawn on each, written with an inter-frame codec (keyframes far apart)."""
    rng = np.random.default_rng(0)
    base = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    with VideoWriter(p, 30.0, (320, 240), quality="compact") as w:
        for k in range(240):
            f = np.roll(base, k * 3, axis=1).copy()
            cv2.putText(f, str(k), (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
            w.write(f)
    return p


@pytest.fixture(scope="module")
def synthetic_video(tmp_path_factory):
    return _write_synthetic(str(tmp_path_factory.mktemp("vid") / "synthetic.mp4"))


def _check(path, n_random=40):
    ref = _opencv_hashes(path)
    assert count_frames(path) == len(ref)
    seq = [(k, _md5(f)) for k, f in iter_frames(path)]
    assert [k for k, _ in seq] == list(range(len(ref)))
    assert [h for _, h in seq] == ref, "sequential frames differ from OpenCV's decode"
    src = FrameSource(path)
    random.seed(3)
    ks = random.sample(range(len(ref)), min(n_random, len(ref))) + [len(ref) - 1, 0, len(ref) // 2, len(ref) // 2 + 1,
                                                                    len(ref) // 2 - 1]
    for k in ks:
        assert _md5(src.get(k)) == ref[k], f"random access to frame {k} returned the wrong frame"
    assert src.get(len(ref)) is None and src.get(-1) is None
    # iter_frames from the middle
    mid = len(ref) // 3
    first = next(iter_frames(path, mid, mid + 5))
    assert first[0] == mid and _md5(first[1]) == ref[mid]
    src.close()


def test_frame_exact_synthetic(synthetic_video):
    _check(synthetic_video)


@pytest.mark.skipif(not os.path.isfile(LAB_VIDEO), reason="lab video not present")
def test_frame_exact_lab_video():
    _check(LAB_VIDEO, n_random=30)


@pytest.mark.skipif(not os.path.isfile(LAB_VIDEO), reason="lab video not present")
def test_random_access_speed():
    src = FrameSource(LAB_VIDEO)
    random.seed(5)
    t = time.time()
    for k in random.sample(range(src.frame_count), 10):
        src.get(k)
    per = (time.time() - t) / 10
    assert per < 1.5, f"random access takes {per:.2f} s"
