"""Robust tracking against the synthetic stress scenarios (tools/stress.py).

Each scenario pushes one difficulty; robust mode must keep every visible
marker (or nearly) without a single wrong position, and stay accurate. The
MATLAB-mode results are pinned too, so a change that alters MATLAB behaviour
shows up here as well as in the parity tests."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import stress  # noqa: E402

SCENARIOS = {s.name: s for s in stress.scenarios()}

# name: (min tracked %, max error px of the correct positions) in robust mode; never a wrong position
ROBUST = {
    "speed_12px": (100, 0.1),
    "speed_16px": (100, 0.1),
    "oscillate_a40_T12": (100, 0.1),
    "jerk_rebound": (100, 0.1),
    "vibration": (100, 0.2),
    "rotate_8deg": (100, 0.1),
    "noise_20": (100, 0.3),
    "motion_blur": (100, 0.1),
    "tilt": (100, 0.5),
    "occlude_all_20": (100, 0.1),
    "occluder_bar": (95, 3.0),
    "textured_bg": (100, 1.5),
    "camera_shake": (100, 0.6),
    "pass_by_1.2D": (100, 0.6),
    "distractor": (100, 6.0),
    "leave_frame": (97, 0.1),
    "dense": (100, 0.1),
    "blackout": (100, 0.1),
    "edge_drift": (85, 0.1),
}

# MATLAB mode (the translation of the lab's code): what it does today
MATLAB = {
    "speed_8px": 21.7,
    "vibration": 2.2,
    "occlude_all_20": 60.7,
    "leave_frame": 38.7,
}


@pytest.mark.parametrize("name", sorted(ROBUST))
def test_robust_scenario(name):
    rate, max_err = ROBUST[name]
    r = stress.run(SCENARIOS[name], stress.SETTINGS["robust"])
    assert r["wrong"] == 0, r
    assert r["tracked"] >= rate, r
    assert r["max"] <= max_err, r


@pytest.mark.parametrize("name", sorted(MATLAB))
def test_matlab_mode_unchanged(name):
    r = stress.run(SCENARIOS[name], stress.SETTINGS["matlab"])
    assert abs(r["tracked"] - MATLAB[name]) < 0.05, r
