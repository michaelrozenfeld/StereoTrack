"""Batch tracking: points found automatically in new videos whose markers start
somewhere else, then tracked; a video without the markers goes to review."""
import os

import numpy as np
import pytest

from stereotrack.core.batch import (Batch, BatchItem, add_folders, add_videos, batch_dir, find_points, first_frame, list_batches,
                                   locate, references, repair, run_batch, work)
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


def _video(path, origin, markers=True, n=N):
    with VideoWriter(path, 30.0, (320, 240), quality="h264") as vw:
        for k in range(n):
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


def test_batch_is_saved_and_continued(batch_setup):
    """Search only, close, reopen: the found points, a hand correction and the
    state come back; an interrupted tracking is tracked again; the template's
    last frame range does not limit the batch's videos."""
    p0, vids, origins = batch_setup
    p = Project.load(p0.path)
    p.run_settings.frameRange = (0, 4)                   # left over from a normal run of the template project
    b = Batch(batch_dir(p), p.point_names, [BatchItem([v]) for v in (vids[1], vids[2], vids[4])])
    work(p, b)                                           # tracking off: search only
    assert [it.status for it in b.items] == ["found", "found", "review"]
    b.items[2].found[1].xy[:] = origins[0] + LAYOUT + 5  # corrected by hand and accepted
    b.items[2].status = "found"
    b.items[1].status = "tracking"                       # as if closed while tracking
    b.save()
    assert b.folder in list_batches(p)
    b2 = Batch.load(b.folder)
    assert [it.status for it in b2.items] == ["found"] * 3
    np.testing.assert_allclose(b2.items[0].found[1].xy, b.items[0].found[1].xy)
    np.testing.assert_allclose(b2.items[2].found[1].xy, origins[0] + LAYOUT + 5)
    b2.tracking = True
    work(p, b2)
    assert [it.status for it in b2.items] == ["tracked"] * 3
    assert [os.path.basename(it.run_dir) for it in b2.items] == ["trial1", "trial2", "empty"]
    c = RunResults.load(b2.items[0].run_dir).cams[0]
    assert np.isfinite(c.X[-1]).all() and c.n_frames == N
    assert b2.items[0].quality == "ok" and b2.items[0].quality_note == ""
    b3 = Batch.load(b.folder)
    assert b3.items[0].run_dir == b2.items[0].run_dir and b3.items[0].quality == "ok"
    # the project's points changed: videos not tracked yet are searched again, tracked ones stay
    b2.items.append(BatchItem([vids[3]], "found", found=dict(b2.items[0].found)))
    assert b2.sync_points(p.point_names + ["extra"]) == 1
    assert b2.items[-1].status == "pending" and b2.items[0].status == "tracked"


def test_frames_and_parallel(batch_setup, tmp_path):
    """A start frame where the markers are hidden: they are found on a later
    frame and tracked from there to the end frame; two videos tracked at
    once in worker processes give the same result as one at a time."""
    p, vids, origins = batch_setup
    late = str(tmp_path / "late.mp4")
    from stereotrack.core.overlays import VideoWriter
    with VideoWriter(late, 30.0, (320, 240), quality="h264") as vw:
        for k in range(N):
            vw.write(_render(origins[2], k, markers=k >= 4, seed=k))      # markers appear on frame 4
    b = Batch(str(tmp_path / "B"), p.point_names, [BatchItem([late]), BatchItem([vids[1]]), BatchItem([vids[3]])])
    b.set_range(None, 2, 25)
    b.set_range(b.items[2], 0, None)                     # its own range: the whole video
    b.tracking = True
    work(p, b, workers=2)
    assert [it.status for it in b.items] == ["tracked"] * 3, [it.message for it in b.items]
    assert b.items[0].frame == 4 and "frame 4" in b.items[0].message      # 2 + round(0.1 * 23): the first try found them
    assert b.items[1].frame == 2 and b.items[2].frame == 0
    for it, o, first, last in ((b.items[0], origins[2], 4, 25), (b.items[1], origins[1], 2, 25),
                               (b.items[2], origins[3], 0, N - 1)):
        c = RunResults.load(it.run_dir).cams[0]
        ok = np.flatnonzero(np.isfinite(c.X[:, 0]))
        assert (ok[0], ok[-1]) == (first, last), it.label
        truth = o + LAYOUT[None] + np.arange(c.n_frames)[:, None, None] * VEL
        assert np.nanmax(np.hypot(c.X - truth[..., 0], c.Y - truth[..., 1])) < 0.3
    b2 = Batch.load(b.folder)
    assert (b2.start, b2.end, b2.items[2].start, b2.items[0].frame) == (2, 25, 0, 4)
    assert b2.set_range(None, 3, 25) == 0                # tracked videos are not searched again


def test_trial_folders(tmp_path):
    """One trial per folder, named after it, Camera 1's video first; the
    parent of the trial folders adds them all; odd folders are skipped."""
    for d, files in {"circ_test01": ["circNew_test01_cam2.mp4", "circNew_test01_cam1.mp4", "notes.txt"],
                     "tri_test01": ["a_cam1.MP4", "a_cam2.mp4"], "odd": ["only_cam1.mp4"], "empty": []}.items():
        os.makedirs(tmp_path / "all" / d)
        for f in files:
            (tmp_path / "all" / d / f).write_bytes(b"")
    b = Batch(str(tmp_path / "B"), ["a"])
    skipped = add_folders(b, [str(tmp_path / "all")], 2)
    assert [it.label for it in b.items] == ["circ_test01", "tri_test01"]
    assert [os.path.basename(v) for v in b.items[0].videos] == ["circNew_test01_cam1.mp4", "circNew_test01_cam2.mp4"]
    assert skipped == ["odd: 1 videos, not 2"]
    assert add_folders(b, [str(tmp_path / "all" / "tri_test01")], 2) == ["tri_test01: already in the batch"]
    b.save()
    assert [it.label for it in Batch.load(b.folder).items] == ["circ_test01", "tri_test01"]


def test_pairing_by_name(batch_setup, tmp_path):
    """Two cameras: videos pair by name without the camera tag, in any order;
    names that say nothing pair in sorted order; a pair can be changed; pairs
    of different lengths go to review."""
    b = Batch("", ["a"])
    add_videos(b, 1, ["x/Trial02_cam2.mp4", "x/trial01_cam2.mp4"], 2)       # Camera 2 first
    add_videos(b, 0, ["x/trial01_cam1.mp4", "x/trial03_cam1.mp4", "x/Trial02_cam1.mp4"], 2)
    assert [[os.path.basename(v) for v in it.videos] for it in b.items] == [
        ["Trial02_cam1.mp4", "Trial02_cam2.mp4"], ["trial01_cam1.mp4", "trial01_cam2.mp4"], ["trial03_cam1.mp4", ""]]
    b2 = Batch("", ["a"])
    add_videos(b2, 0, ["L/b.mp4", "L/a.mp4"], 2)
    add_videos(b2, 1, ["R/2.mp4", "R/1.mp4"], 2)                             # no name in common: sorted order
    assert [it.videos for it in b2.items] == [["L/a.mp4", "R/1.mp4"], ["L/b.mp4", "R/2.mp4"]]
    b2.items[1].status = "found"
    repair(b2, b2.items[0], 1, "R/2.mp4")
    assert [it.videos[1] for it in b2.items] == ["R/2.mp4", "R/1.mp4"]
    assert [it.status for it in b2.items] == ["pending", "pending"]
    b2.items[1].status = "tracked"
    with pytest.raises(ValueError):
        repair(b2, b2.items[0], 1, "R/1.mp4")
    p, vids, origins = batch_setup
    short = _video(str(tmp_path / "short.mp4"), origins[1], n=N // 2)
    it = locate(p, BatchItem([vids[1], short]), references(p))
    assert it.status == "review" and "differ in length" in it.message


def test_batch_page(batch_setup, qtbot, tmp_path):
    """From the Batch page: find, correct a point by hand, accept, then track in
    the background while another page is shown; reopening the project brings
    the batch back."""
    from PySide6.QtWidgets import QApplication
    from stereotrack.gui import theme
    from stereotrack.gui.main_window import MainWindow
    p0, vids, origins = batch_setup
    p = Project.load(p0.path)
    p.save(str(tmp_path / "gui" / "p.stproj"))
    theme.apply_theme(QApplication.instance())
    w = MainWindow()
    qtbot.addWidget(w)
    w.error = lambda *a, **k: pytest.fail(str(a))
    w.set_project(Project.load(p.path), "track")
    w.batch_tracking()
    page = w.pages["batch"]
    assert w._current is page
    page.batch.items = [BatchItem([vids[1]]), BatchItem([vids[4]])]
    page._save()
    page.end_box.setValue(20)
    page.workers.setValue(2)                                 # tracked in two worker processes
    assert page.batch.end == 20 and Batch.load(page.batch.folder).end == 20
    page._refresh()
    page.find()
    qtbot.waitUntil(lambda: page.task is None, timeout=60000)
    assert [it.status for it in page.items] == ["found", "review"]
    assert w.step_buttons["batch"].state == "warn"
    page.table.selectRow(1)                                  # the empty video: place the points by hand
    f = page.items[1].found[1]
    f.xy[:] = np.nan
    page.pt_box.setCurrentIndex(0)
    for xy in origins[0] + LAYOUT + [5, 5]:                  # each click places the next point
        page.click(*xy)
    np.testing.assert_allclose(f.xy, origins[0] + LAYOUT + 5)
    page.click(*f.xy[0])                                     # a click on a point picks it ...
    assert page.pt_box.currentIndex() == 0
    np.testing.assert_allclose(f.xy[0], origins[0] + 5)
    page.click(*(f.xy[0] + [-3, 0]))                         # ... and the next click moves it
    np.testing.assert_allclose(f.xy[0], origins[0] + [2, 5])
    assert page.items[1].status == "review"
    page.accept_points()
    assert page.items[1].status == "found"
    page.track()
    w.show_page("results")                                   # the batch keeps running meanwhile
    qtbot.waitUntil(lambda: page.task is None, timeout=120000)
    assert [it.status for it in page.items] == ["tracked", "tracked"]
    assert all(it.run_dir in w.project.runs for it in page.items)
    assert page.items[0].quality == "ok" and page.table.item(0, 2).text() == "good"
    c = RunResults.load(page.items[0].run_dir).cams[0]
    assert np.flatnonzero(np.isfinite(c.X[:, 0]))[-1] == 20     # the batch's end frame
    page.open_result(0)                                      # double-click: the video's run in Results
    assert w._current is w.pages["results"] and w.results.run_dir == page.items[0].run_dir
    w.show_page("batch")
    folder = page.batch.folder
    w.set_project(Project.load(p.path), "batch")             # reopened: the saved batch and its runs come back
    assert page.batch.folder == folder and [it.status for it in page.items] == ["tracked", "tracked"]
    assert all(it.run_dir in w.project.runs for it in page.items)
    assert page.items[1].quality == "problem" and w.step_buttons["batch"].state == "warn"   # no markers: poor
    page.table.selectRow(0)                                  # one video as a project of its own
    page.open_as_project()
    q = w.project
    assert q.path == os.path.join(folder, "trial1.stproj") and q.runs == [page.items[0].run_dir]
    assert q.cameras[0].video == vids[1] and w._current is w.pages["results"]
    w.project.dirty = False
