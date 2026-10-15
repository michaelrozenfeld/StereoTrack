"""Shared test setup. GUI tests run offscreen; tests that need the lab's
videos and MATLAB results are skipped when S:\\LAB is not present."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# keep the tests out of the user's settings (recent projects, GPU switch)
os.environ.setdefault("STEREOTRACK_SETTINGS_DIR", os.path.join(__import__("tempfile").gettempdir(), "stereotrack-test-settings"))
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

LAB = "S:/LAB"
LINEAR_RESULTS = f"{LAB}/Linear stage tracking/10mm/TMRun_2026-10-10_13-53-55/TMResults.mat"
DELTA_RESULTS = f"{LAB}/Tracking/Test Videos/TMRun_2026-10-10_13-37-17/TMResults.mat"
PROANALYST = f"{LAB}/Linear stage tracking/10mm/MANUAL TRACKING"

needs_lab = pytest.mark.skipif(not os.path.isfile(LINEAR_RESULTS), reason="lab data (S:\\LAB) not present")


def import_project(results_path: str, folder: str, end_frame: int | None = None):
    """A project made from a MATLAB TMResults.mat, as File > Import does."""
    from stereotrack.core import matlab_io as mio
    from stereotrack.core.project import Project
    R = mio.load_tmresults(results_path)
    p = Project.from_matlab_configs(R["config"], R["calibrationFile"], [results_path] * len(R["config"]),
                                    project_path=os.path.join(folder, "p.stproj"))
    p.end_frame = end_frame
    p.save()
    return p


@pytest.fixture(scope="session")
def linear_run(tmp_path_factory):
    """The 10 mm stage project tracked headless over frames 0-399 (shared)."""
    if not os.path.isfile(LINEAR_RESULTS):
        pytest.skip("lab data not present")
    from stereotrack.core.pipeline import make_run_dir, run_tracking
    folder = str(tmp_path_factory.mktemp("linear"))
    p = import_project(LINEAR_RESULTS, folder, end_frame=399)
    s = p.run_settings
    s.trackingVideos = s.flaggedVideo = s.qcFigures = False
    s.frameRange = p.frame_range()
    os.makedirs(p.runs_dir, exist_ok=True)
    R = run_tracking(p.jobs(), s, make_run_dir(p.runs_dir), p.calibration, p.output_frame)
    p.runs.append(R.run_dir)
    p.save()
    return p, R
