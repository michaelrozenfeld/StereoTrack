"""Batch tracking: points found automatically in new videos whose markers start
somewhere else, then tracked; a video without the markers goes to review."""
import os

import numpy as np
import pytest

from stereotrack.core.batch import BatchItem, batch_dir, find_points, first_frame, references, run_batch
from stereotrack.core.overlays import VideoWriter
from stereotrack.core.project import PointCam, Project
from stereotrack.core.results import RunResults

LAYOUT = np.array([[0.0, 0.0], [60.0, 8.0], [25.0, 55.0]])     # marker centres relative to the first one
D = 20.0
N = 30
VEL = np.array([0.8, -0.4])                                      # px per frame


def _render(origin, k, h=240, w=320, markers=True, seed=0):
    rng = np.random.default_rng(seed)
    bg = 190 + 6 * rng.standard_normal((h, w))
    ys, xs = np.mgrid[1:h + 1, 1:w + 1].astype(float)               # MATLAB pixels
    img = bg.copy()
    if markers:
        for c in origin + LAYOUT + k * VEL:
            cov = np.clip(D / 2 - np.hypot(xs - c[0], ys - c[1]) + 0.5, 0, 1)
            img = img * (1 - cov) + 35 * cov
    g = np.clip(img + rng.normal(0, 1.0, img.shape), 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def _video(path, origin, markers=True):
    with VideoWriter(path, 30.0, (320, 240), quality="h264") as vw:
        for k in range(N):
            vw.write(_render(origin, k, markers=markers, seed=k))
    return path


@pytest.fixture(scope="module")
def batch_setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("batch")
    origins = [np.array([60.0, 50.0]), np.array([150.0, 120.0]), np.array([95.5, 70.25]), np.array([40.0, 140.0])]
    vids = [_video(str(d / f"trial{i}.mp4"), o) for i, o in enumerate(origins)]
    vids.append(_video(str(d / "empty.mp4"), origins[0], markers=False))
    p = Project(path=str(d / "proj" / "p.stproj"))
    p.single_camera = True
    p.set_video(1, vids[0])
    for i, xy in enumerate(origins[0] + LAYOUT):
        pt = p.add_point()
        pt.cams[1] = PointCam(xy=[float(xy[0]), float(xy[1])], type="marker", size_px=D)
    s = p.run_settings
    s.trackingVideos = s.flaggedVideo = s.qcFigures = False
    p.save()
    return p, vids, origins


def test_find_points_anywhere_in_the_frame(batch_setup):
    p, vids, origins = batch_setup
    ref = references(p)[0]
    for v, o in zip(vids[1:4], origins[1:]):
        f = find_points(first_frame(v), ref)
        assert f.ok, f.problems
        assert np.max(np.abs(f.xy - (o + LAYOUT))) < 0.3
        assert f.layout_ncc > 0.9 and f.margin > 0.2
    f = find_points(first_frame(vids[4]), ref)
    assert not f.ok                                                   # no markers: not accepted


def test_run_batch_tracks_found_videos_and_skips_review(batch_setup):
    p, vids, origins = batch_setup
    items = [BatchItem([v]) for v in vids[1:]]
    out = batch_dir(p)
    run_batch(p, items, out)
    assert [it.status for it in items] == ["tracked"] * 3 + ["review"]
    assert os.path.isfile(os.path.join(out, "batch_summary.csv"))
    for it, o in zip(items[:3], origins[1:]):
        R = RunResults.load(it.run_dir)
        c = R.cams[0]
        truth = o + LAYOUT[None, :, :] + np.arange(c.n_frames)[:, None, None] * VEL
        err = np.hypot(c.X - truth[..., 0], c.Y - truth[..., 1])
        assert np.isfinite(err).all() and err.max() < 0.3
        assert it.tracked_pct == 100


def test_two_cameras_and_cli(batch_setup, tmp_path):
    """Two cameras (here without a calibration): each camera's points are found in its own video of the pair."""
    from stereotrack.cli import main
    p1, vids, origins = batch_setup
    p = Project.load(p1.path)
    p.path = str(tmp_path / "two" / "p2.stproj")
    p.single_camera = False
    p.set_video(2, vids[1])
    for pt, xy in zip(p.points, origins[1] + LAYOUT):
        pt.cams[2] = PointCam(xy=[float(xy[0]), float(xy[1])], type="marker", size_px=D)
    p.save()
    main(["batch", p.path, vids[2], vids[3], "--cam2", vids[0], vids[2], "--no-videos"])
    p = Project.load(p.path)
    assert len(p.runs) == 2
    R = RunResults.load(p.runs[0])
    assert R.cams[0].video_path == vids[2] and R.cams[1].video_path == vids[0]
    assert abs(R.cams[0].X[0, 0] - origins[2][0]) < 0.3 and abs(R.cams[1].X[0, 0] - origins[0][0]) < 0.3


def test_batch_window(batch_setup, qtbot, monkeypatch):
    """Find, correct a point by hand, accept, track, from the batch window."""
    from PySide6.QtWidgets import QApplication
    from stereotrack.gui import theme
    from stereotrack.gui.batch_dialog import BatchDialog
    from stereotrack.gui.main_window import MainWindow
    p, vids, origins = batch_setup
    theme.apply_theme(QApplication.instance())
    w = MainWindow()
    qtbot.addWidget(w)
    w.error = lambda *a, **k: pytest.fail(str(a))
    w.set_project(Project.load(p.path), "track")
    dlg = BatchDialog(w)
    qtbot.addWidget(dlg)
    dlg.items = [BatchItem([vids[1]]), BatchItem([vids[4]])]
    dlg._refresh()
    dlg.find()
    qtbot.waitUntil(lambda: dlg.task is None, timeout=60000)
    assert [it.status for it in dlg.items] == ["found", "review"]
    dlg.table.selectRow(1)                                   # the empty video: place the points by hand
    for xy in origins[0] + LAYOUT + [5, 5]:
        dlg.click(*xy)
    assert dlg.items[1].status == "review"
    dlg.accept_points()
    assert dlg.items[1].status == "found"
    dlg.track()
    qtbot.waitUntil(lambda: dlg.task is None, timeout=120000)
    assert [it.status for it in dlg.items] == ["tracked", "tracked"]
    assert all(it.run_dir in w.project.runs for it in dlg.items)
    w.project.dirty = False
