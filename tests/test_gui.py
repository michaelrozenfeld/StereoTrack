"""GUI tests (offscreen, pytest-qt): pages, preview = run, per-camera
settings, 2D calibration, playback, analyses, failed runs."""
from __future__ import annotations

import glob
import os
import threading

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from conftest import PROANALYST, import_project, needs_lab, LINEAR_RESULTS


@pytest.fixture
def window(qtbot):
    from stereotrack.gui import theme
    from stereotrack.gui.main_window import MainWindow
    from PySide6.QtWidgets import QApplication
    theme.apply_theme(QApplication.instance())
    w = MainWindow()
    w.resize(1500, 950)
    qtbot.addWidget(w)
    w.errors = []
    w.error = lambda title, exc, tb=None: w.errors.append(f"{title}: {exc}\n{tb or ''}")
    w.show()
    yield w
    for p in w.pages.values():
        if hasattr(p, "shutdown"):
            p.shutdown()
    if w.project is not None:
        w.project.dirty = False


@needs_lab
def test_every_page_opens(window, qtbot, linear_run):
    p, _ = linear_run
    window.open_project(p.path)
    for key in ("videos", "calibration", "points", "tune", "track", "results", "analyze"):
        window.show_page(key)
        qtbot.wait(150)
        assert window._current.key == key
    rp = window.pages["results"]
    for t in range(rp.tabs.count()):
        rp.tabs.setCurrentIndex(t)
        qtbot.wait(100)
    assert not window.errors, window.errors


@needs_lab
def test_preview_matches_run_after_jumps(window, qtbot, linear_run):
    """What Preview & tune shows must be exactly what the run produced, also
    after jumping backwards (resuming from a checkpoint needs an exact seek)."""
    p, R = linear_run
    window.open_project(p.path)
    window.show_page("tune")
    tp = window.pages["tune"]
    for cam in (1, 2):
        tp.tabs.setCurrentIndex(cam - 1)
        qtbot.wait(200)
        for k in (350, 120, 251, 399, 30):
            tp.timeline.set_frame(k)
            qtbot.waitUntil(lambda: tp._last is not None and tp._last["frame"] == k and tp._last["output"] is not None,
                            timeout=60000)
            c = R.cams[cam - 1]
            got = tp._last["output"].xy[0]
            assert np.array_equal(got, [c.X[k, 0], c.Y[k, 0]]), f"cam{cam} frame {k}: preview {got} != run"


@needs_lab
def test_per_camera_settings_are_applied(window, qtbot, tmp_path):
    p = import_project(LINEAR_RESULTS, str(tmp_path))
    window.open_project(p.path)
    window.show_page("tune")
    tp = window.pages["tune"]
    tp.unlink.setChecked(True)                       # different settings for each camera
    tp.tabs.setCurrentIndex(1)
    qtbot.wait(100)
    tp.ncc.setValue(0.55)                            # edit Camera 2 only
    pr = window.project
    assert pr.params_for(2).nccMin == pytest.approx(0.55)
    assert pr.params_for(1).nccMin == pytest.approx(0.7)
    assert "Camera 2" in tp.which.text()
    tp.tabs.setCurrentIndex(0)
    qtbot.wait(100)
    assert tp.ncc.value() == pytest.approx(0.7)      # panel shows Camera 1's own value
    tp.unlink.setChecked(False)                      # link again: the shown camera's settings become shared
    assert pr.per_camera_params is None and pr.params_for(2).nccMin == pytest.approx(0.7)
    tp.ncc.setValue(0.6)
    assert pr.params_for(1).nccMin == pytest.approx(0.6) and pr.params_for(2).nccMin == pytest.approx(0.6)


@needs_lab
def test_2d_calibration_track_and_playback(window, qtbot, tmp_path, monkeypatch):
    from stereotrack.core.project import Project
    from stereotrack.core.scale import ScaleCalibration
    p = Project(path=str(tmp_path / "t2d.stproj"), name="t2d")
    p.single_camera = True
    p.set_video(1, "S:/LAB/Linear stage tracking/10mm/Cam1_10mm_Round2.mp4")
    p.end_frame = 299
    p.save()
    window.set_project(p, "calibration")
    panel = window.pages["calibration"].scale2d
    assert window.pages["calibration"].stack.currentIndex() == 1
    panel.start_calibrating()
    panel._click(400.0, 900.0)
    panel._click(1500.25, 700.5)
    panel.dist.setValue(25.0)
    calfile = str(tmp_path / "scale.json")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (calfile, "")))
    panel.confirm_save()
    sc = window.project.scale_calibration
    assert sc is not None and sc.units_per_px == pytest.approx(25.0 / np.hypot(1100.25, 199.5))
    assert ScaleCalibration.load(calfile).units_per_px == pytest.approx(sc.units_per_px)
    with pytest.raises(ValueError):
        ScaleCalibration.load("S:/LAB/Linear stage tracking/FinalStereoCalibration.mat")
    window.show_page("points")
    pp = window.pages["points"]
    pp.diam.setValue(50)
    pp.list.setCurrentRow(0)
    pp._click(1215.0, 696.0)
    assert window.project.points_complete()
    window.show_page("track")
    tp = window.pages["track"]
    for cb in (tp.videos, tp.flagged, tp.figs):
        cb.setChecked(False)
    tp.start()
    qtbot.waitUntil(lambda: tp.task is None, timeout=180000)
    R = window.results
    assert R is not None and R.scale is not None
    csv = os.path.join(R.run_dir, "Tracks_mm.csv")
    assert os.path.isfile(csv) and open(csv).readline().startswith("Frame,Time_s,point1_x_mm")
    # playback on the Results tab
    window.show_page("results")
    tl = window.pages["results"].timeline
    tl.set_frame(0)
    tl.toggle_play()
    qtbot.wait(2000)
    tl.pause()
    assert 25 <= tl.frame <= 75, f"played {tl.frame} frames in 2 s at 30 fps"
    tl.set_frame(290)
    tl.toggle_play()
    qtbot.waitUntil(lambda: not tl.playing, timeout=5000)
    assert tl.frame == 299
    assert not window.errors, window.errors


@needs_lab
def test_analysis_panels_run(window, qtbot, linear_run):
    p, _ = linear_run
    window.open_project(p.path)
    window.show_page("analyze")
    ap = window.pages["analyze"]
    ap.panels[4].f1.setText(f"{PROANALYST}/Cam1_10mm_Round2 - PRO ANALYST.txt")
    ap.panels[4].f2.setText(f"{PROANALYST}/Cam2_10mm_Round2 - PRO ANALYST.txt")
    ran = 0
    for i, panel in enumerate(ap.panels):
        ap.list.setCurrentRow(i)
        qtbot.wait(50)
        if not panel.form_card.isEnabled():
            assert panel.needs_points > len(window.results.point_names)
            continue
        panel.run()
        qtbot.waitUntil(lambda: panel.task is None, timeout=120000)
        assert panel.result_card.isVisible() and panel.headline.text()
        ran += 1
    assert ran == 4 and not window.errors, window.errors


def test_failed_and_cancelled_runs_are_marked(tmp_path):
    from stereotrack.core.pipeline import Cancelled, CameraJob, RunSettings, run_status, run_tracking
    from stereotrack.core.tracker import CameraConfig
    from test_video import _write_synthetic
    vid = _write_synthetic(str(tmp_path / "v.mp4"))
    cfg = CameraConfig(camera=1, point_names=["p"], point_type=["marker"], size_px=np.array([40.0]),
                       feature_template_px=np.array([np.nan]), initial_xy=np.array([[3.0, 3.0]]))   # template leaves the frame
    s = RunSettings(trackingVideos=False, flaggedVideo=False, qcFigures=False)
    d = str(tmp_path / "run_failed")
    with pytest.raises(ValueError):
        run_tracking([CameraJob(1, vid, 30.0, cfg)], s, d)
    assert run_status(d) == "failed"
    cfg.initial_xy = np.array([[160.0, 120.0]])
    ev = threading.Event()
    ev.set()
    d2 = str(tmp_path / "run_cancelled")
    with pytest.raises(Cancelled):
        run_tracking([CameraJob(1, vid, 30.0, cfg)], s, d2, cancel=ev)
    assert run_status(d2) == "cancelled"
    d3 = str(tmp_path / "run_ok")
    run_tracking([CameraJob(1, vid, 30.0, cfg)], s, d3)
    assert run_status(d3) == "complete"
    assert cfg.start_frame == 0 and not cfg.templates     # the caller's config is not modified


@needs_lab
def test_long_frame_status_does_not_resize_window(window, qtbot, linear_run):
    """Regression: the status line under the review video (flags of every
    point on the current frame) used to widen the whole window as playback
    hit frames with long messages, pushing Camera 2 off-screen."""
    p, _ = linear_run
    window.open_project(p.path)
    window.show_page("results")
    qtbot.wait(300)
    rp = window.pages["results"]
    w0, v0 = window.width(), rp.views[1].width()
    long_msg = "   ·   ".join(f"Cam{c} point{m}: ambiguous" for c in (1, 2) for m in range(12))
    for _ in range(3):
        rp.frame_info.setText("t = 1.0000 s   " + long_msg)
        qtbot.wait(100)
    assert window.width() == w0, f"window grew from {w0} to {window.width()} px"
    assert abs(rp.views[1].width() - v0) <= 2
    assert rp.frame_info.toolTip().endswith("ambiguous")      # full text still available
    tl = rp.timeline
    tl.set_frame(0)
    tl.speed.setCurrentIndex(6)                                 # Max: every frame, as fast as possible
    tl.toggle_play()
    qtbot.waitUntil(lambda: not tl.playing, timeout=60000)      # plays to the end of the 400 frames
    assert tl.frame == 399
    assert window.width() == w0 and abs(rp.views[1].width() - v0) <= 2, "window resized during playback"


@needs_lab
def test_robust_option_in_tune_page(window, qtbot, tmp_path):
    p = import_project(LINEAR_RESULTS, str(tmp_path))
    window.open_project(p.path)
    window.show_page("tune")
    tp = window.pages["tune"]
    assert not tp.robust.isChecked() and not tp.lostmax.isEnabled()      # off by default (MATLAB)
    tp.robust.setChecked(True)
    tp.lostmax.setValue(6.0)
    pr = window.project
    assert pr.params_for(1).robust and pr.params_for(2).lostSearchMax == 6.0 and tp.lostmax.isEnabled()
    pr.save()
    from stereotrack.core.project import Project
    q = Project.load(pr.path)
    assert q.params.robust and q.params.lostSearchMax == 6.0                # saved with the project
    tp.timeline.set_frame(60)
    qtbot.waitUntil(lambda: tp._last is not None and tp._last["frame"] == 60 and tp._last["output"] is not None,
                    timeout=60000)
    assert not window.errors
