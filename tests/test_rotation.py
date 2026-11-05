"""Rotating markers (tools/rotation.py): the circular template must stay
accurate where the square one is pulled off by an edge turning inside the
template, and the default stays the MATLAB square."""
from __future__ import annotations

import os
import sys

from stereotrack.core.tracker import TrackParams

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import rotation  # noqa: E402


def test_circular_template_resists_rotation():
    sq = rotation.run("edge", TrackParams(searchHalfPx=10))
    ci = rotation.run("edge", TrackParams(searchHalfPx=10, templateShape="circle", templatePad=0.25))
    assert sq["tracked"] == ci["tracked"] == 100
    assert ci["rms"] < 0.6 * sq["rms"] and ci["max"] < 0.6 * sq["max"]
    assert ci["ncc_rot"] > 0.9 > sq["ncc_rot"]


def test_rotation_search_follows_the_angle():
    r = rotation.run("clutter", TrackParams(searchHalfPx=10, rotationStep=2.0))
    assert r["tracked"] == 100 and r["ncc_rot"] > 0.95 and r["rms"] < 0.15


def test_defaults_are_matlab():
    p = TrackParams()
    assert p.templateShape == "square" and p.rotationStep == 0
