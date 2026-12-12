"""Command line: headless runs and imports.

    stereotrack                              open the GUI
    stereotrack <project.stproj>             open a project in the GUI
    stereotrack run <project.stproj> [--no-videos] [--filled]
    stereotrack import-matlab <TMConfig_Cam1.mat> [<TMConfig_Cam2.mat>] [--calibration C.mat] -o <project.stproj>
    stereotrack import-matlab <TMResults.mat> -o <project.stproj>
    stereotrack batch <project.stproj> <video>... [--cam2 <video>...] [--track-review] [--no-videos]
    stereotrack reconstruct <run folder> [--rotation X -90]
    stereotrack summary <run folder>
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _progress(f, m):
    sys.stdout.write(f"\r[{f * 100:5.1f}%] {m[:110]:<110}")
    sys.stdout.flush()


def cmd_run(a):
    from .core.pipeline import make_run_dir, run_tracking
    from .core.project import Project
    p = Project.load(a.project)
    missing = p.missing_videos()
    if missing:
        sys.exit("Missing video for camera " + ", ".join(map(str, missing)) + ". Open the project in the GUI to locate it.")
    if a.no_videos:
        p.run_settings.trackingVideos = False
        p.run_settings.flaggedVideo = False
    if a.filled:
        p.run_settings.exportTracks = "Gap-filled"
    s = p.run_settings
    s.frameRange = p.frame_range()
    os.makedirs(p.runs_dir, exist_ok=True)
    run_dir = make_run_dir(p.runs_dir)
    t = time.time()
    R = run_tracking(p.jobs(), s, run_dir, p.calibration if p.stereo else None, p.output_frame, _progress,
                     scale=p.scale_calibration if p.single_camera else None)
    p.runs.append(run_dir)
    p.save()
    print(f"\nDone in {time.time() - t:.1f} s -> {run_dir}")
    for w in R.warnings:
        print("  warning:", w)


def cmd_batch(a):
    """The project's points found in each video and tracked (see core/batch.py).
    Two cameras: the videos are Camera 1's and --cam2 Camera 2's, paired in sorted order.
    Folders instead of videos: one trial per folder (see core.batch.add_folders)."""
    from .core.batch import Batch, BatchItem, add_folders, batch_dir, run_batch
    from .core.project import Project
    p = Project.load(a.project)
    if a.no_videos:
        p.run_settings.trackingVideos = False
        p.run_settings.flaggedVideo = False
    dirs = [v for v in a.videos if os.path.isdir(v)]
    if dirs:
        if len(dirs) < len(a.videos) or a.cam2:
            sys.exit("Give either trial folders or videos, not both.")
        b = Batch("", p.point_names)
        for why in add_folders(b, dirs, len(p.camera_ids)):
            print(f"Skipped {why}")
        items = b.items
    elif len(p.camera_ids) == 2:
        cam1 = sorted(a.videos)
        cam2 = sorted(a.cam2 or [])
        if len(cam2) != len(cam1):
            sys.exit(f"Two cameras: give as many --cam2 videos as Camera 1 videos ({len(cam1)}).")
        items = [BatchItem([v1, v2]) for v1, v2 in zip(cam1, cam2)]
    else:
        items = [BatchItem([v]) for v in sorted(a.videos)]
    os.makedirs(p.runs_dir, exist_ok=True)
    out = batch_dir(p)
    run_batch(p, items, out, _progress, track_review=a.track_review, workers=a.workers)
    print(f"\nBatch folder: {out}")
    for it in items:
        print(f"  {it.status:<8} {it.label}: {it.message}"
              + (f" ({it.tracked_pct:.1f} % tracked)" if it.status == "tracked" else ""))
        if it.status == "tracked":
            p.runs.append(it.run_dir)
    p.save()


def cmd_import(a):
    from .core import matlab_io as mio
    from .core.project import Project
    files = a.files
    if len(files) == 1 and os.path.basename(files[0]).lower().startswith("tmresults"):
        R = mio.load_tmresults(files[0])
        cal = a.calibration or R["calibrationFile"]
        p = Project.from_matlab_configs(R["config"], cal, [os.path.abspath(files[0])] * len(R["config"]),
                                        project_path=os.path.abspath(a.output))
        p.run_settings.maxGap = R["params"]["maxGap"]
        p.run_settings.epiThresholdPx = R["params"]["epiThresholdPx"]
        p.run_settings.reprojThresholdPx = R["params"]["reprojThresholdPx"]
        p.run_settings.exportTracks = R["params"]["exportTracks"]
    else:
        cfgs = [mio.load_tmconfig(f) for f in files]
        p = Project.from_matlab_configs(cfgs, a.calibration, files, project_path=os.path.abspath(a.output))
    p.save()
    print("Project written:", p.path)
    for c in p.active_cameras:
        print(f"  Camera {c.camera}: {c.video} ({'found' if os.path.isfile(c.video) else 'MISSING'}) {c.record_rate_hz:g} Hz")
    print("  Points:", ", ".join(p.point_names), "| calibration:", "yes" if p.calibration else "no")


def cmd_reconstruct(a):
    from .core.calibration import OutputFrame
    from .core.reconstruct import reconstruct_run
    from .core.results import RunResults
    R = RunResults.load(a.run)
    of = OutputFrame(rotation_axis=a.rotation[0], rotation_deg=float(a.rotation[1])) if a.rotation else None
    out = reconstruct_run(R, of)
    print("3D reconstruction written to", out)


def cmd_summary(a):
    from .core.results import RunResults
    from .core.summary import build_summary
    print("\n".join(build_summary(RunResults.load(a.run))))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"run", "batch", "import-matlab", "reconstruct", "summary"}
    if not argv or argv[0] not in commands and not argv[0].startswith("-"):
        from .gui.app import run_gui
        return run_gui(argv[0] if argv else None)
    ap = argparse.ArgumentParser(prog="stereotrack", description="StereoTrack command line")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="track a project without the GUI")
    r.add_argument("project")
    r.add_argument("--no-videos", action="store_true")
    r.add_argument("--filled", action="store_true", help="export gap-filled tracks")
    r.set_defaults(fn=cmd_run)
    b = sub.add_parser("batch", help="find the project's points in many videos and track them all")
    b.add_argument("project")
    b.add_argument("videos", nargs="+", help="videos (Camera 1's with two cameras), or trial folders holding them")
    b.add_argument("--cam2", nargs="+", help="Camera 2 videos, paired with Camera 1's in sorted order")
    b.add_argument("--track-review", action="store_true", help="also track videos whose points were not found confidently")
    b.add_argument("--no-videos", action="store_true")
    b.add_argument("--workers", type=int, default=1, help="videos tracked at once, each in its own process")
    b.set_defaults(fn=cmd_batch)
    i = sub.add_parser("import-matlab", help="make a project from TMConfig_CamN.mat or TMResults.mat")
    i.add_argument("files", nargs="+")
    i.add_argument("--calibration")
    i.add_argument("-o", "--output", required=True)
    i.set_defaults(fn=cmd_import)
    c = sub.add_parser("reconstruct", help="3D reconstruction (mk04) of a run")
    c.add_argument("run")
    c.add_argument("--rotation", nargs=2, metavar=("AXIS", "DEG"))
    c.set_defaults(fn=cmd_reconstruct)
    s = sub.add_parser("summary", help="print a run summary")
    s.add_argument("run")
    s.set_defaults(fn=cmd_summary)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
