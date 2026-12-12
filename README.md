# StereoTrack

Sub-pixel template-matching tracking for one or two synchronized cameras, from video to millimetres, as an installable
Windows app. It is a Python translation of the LE-RRO lab's MATLAB tracker (`TM_Step1_Setup.m`, `TM_Step2_RunAll.m`,
`TM_Step3_VolumeDeviation.m`) and its companion scripts (`reconstruct3D_stereoReconstruct_mk04.m`,
`Known_Motion_Verification.m`, `analyzeTrackingNoise.m`, `Compare_Manual_vs_TM.m`). It needs no MATLAB.

- **Vision, UX and roadmap:** [docs/VISION.md](docs/VISION.md)
- **User guide:** [docs/USER_GUIDE.html](docs/USER_GUIDE.html) (also under Help in the app)

## Install and run

| | |
|---|---|
| Installed app | Run `dist\StereoTrack-Setup-1.0.0.exe` (or `dist\StereoTrack\StereoTrack.exe` without installing) |
| From source | `py -3.13 -m venv .venv`, `.venv\Scripts\pip install -e .[build]`, `.venv\Scripts\python -m stereotrack` |
| Build | `powershell -ExecutionPolicy Bypass -File packaging\build.ps1` (tests → PyInstaller → Inno Setup installer if installed) |
| Tests | `.venv\Scripts\python -m pytest` (all, about 4 min; MATLAB parity and GUI tests need `S:\LAB`), or add `-m "not slow"` (about 2 min) |

## Workflow

`Videos → Calibration → Points → Preview & tune → Track → Results → Analyze`, each a step in the left rail. Every
MATLAB parameter is available under *Advanced* with the MATLAB default.

**Batch tracking** (*Batch tracking* in the sidebar, the Track page or *Tools*; headless: `stereotrack batch PROJECT.stproj V1.mp4 V2.mp4 …
[--cam2 …]`): the project's points are the template. In each new video (or video pair) they are found on the first frame
anywhere in the image, as their layout (all templates matched together, so identical markers keep their identities),
snapped to the marker centres, checked (layout NCC and margin, every point's NCC, no collisions, epipolar distance with a
calibration) and tracked with the project's settings into `runs/Batch_<date>/`, with a `batch_summary.csv`. Videos that
fail a check are marked *needs review*: on the Batch page click a point to pick it and click where it belongs, then
accept, or remove the video. The points are searched as soon as videos are added; *Start tracking* tracks the found ones.
Two cameras' videos are paired by file name with the camera tag left out (`trial01_cam1` / `trial01_cam2`, L/R,
left/right, or the same name in two folders), else in sorted order; a pairing can be changed on the page, and pairs of
different lengths go to review. With one folder per trial, *Add folders…* (or dragging the trial folders onto the
page, or giving folders on the command line) adds each folder's videos as one trial named after the folder, Camera
1's first in sorted order; picking the folder that holds the trial folders adds them all. Each tracked video gets a quality grade from the run's diagnosis; double-click it to
open it in Results, or *Open as project* to work on it alone. The batch is saved in its folder (`batch.json`) after
every change and runs in the background, so the other steps stay usable while it works; reopening the project brings it
back, and *Start tracking* continues where it stopped. A video accepted while the batch runs joins the queue, and
tracked videos appear under Results as they finish. A batch has a frame range (*Frames … to …*), and a video can have its
own: the points are searched on its first frame, else on a few later ones (5, 10, 20 and 40 % into the range), and
tracked from the frame where they are found. *Videos at once* tracks several videos in parallel, each in its own process
(headless: `--workers N`). The layout is searched over position only, not rotation or zoom.

**Rotating markers** (*Preview & tune → Advanced*, both off by default = MATLAB): *Template shape: Circle* compares only
the pixels inside the template's inscribed circle; *Rotation search step* also tries the original template turned a few
degrees each way. `python tools/rotation.py` compares them on markers rotating ±14° (see the results there).

## Verification against the MATLAB programs

| Check | Result |
|---|---|
| Tracking, 10 mm stage (2 cameras × 1998 frames) | same flags, gaps and template choices on every frame; positions 0.011–0.012 px median |
| Tracking, delta video4 (2 cameras × 3 horns) | identical gap, reacquisition and collision frames; 0.002–0.025 px median; differences only where a decision sits on a threshold (see below) |
| Click snap (disc fit) | within 0.03 px of MATLAB's stored positions, same diameters |
| Epipolar distance / reprojection error | 1e-9 px / 1e-12 px |
| 3D reconstruction vs mk04 CSV | 1e-11 mm |
| ProAnalyst TXT export | byte-identical (apart from the date stamp) |
| Gap filling | 1e-13 |
| Step 3 tilt / volume | 1e-9° ; 520.5287 mm³ (MATLAB 520.529), 51.78 mm³ automatic alpha (README 51.8) |
| Comparison script | same displacements (240.984 / 242.035 px, 10.0235 / 10.0465 mm), offsets, limits of agreement |
| Stereo calibration (synthetic rig, known answer) | R within 0.1°, T within 1 mm of 121 mm; JSON and project round trip exact |
| Synthetic known-answer tests | RMS < 0.06 px, no pixel locking, no identity swaps, reacquisition on the reappearing frame, scale following |

The remaining tracking differences come from the video decoder: MATLAB's and FFmpeg's YUV→RGB conversions differ by a
gain of 1.0056 and an offset of 0.8 grey levels (0.5 grey-level residual). NCC ignores gain and offset, so positions agree to
hundredths of a pixel, but a decision sitting exactly on a threshold (a peak of 0.702 vs 0.699 against `nccMin` 0.7, or
two template scales within 0.00005 NCC of each other) can go either way.

## Stress testing (robust tracking)

```
python tools/stress.py             # ~40 synthetic scenarios, MATLAB and robust settings side by side
python tools/stress.py -k occlu -v # one family, with the failing frames
python tools/realcheck.py PROJECT.stproj   # real video: offset from an independent disc-fit centre
```

`tools/stress.py` renders synthetic videos that push one difficulty at a time: speed, reversals, jerks, rotation, vibration,
noise, contrast, flicker, defocus, motion blur, compression, shadows, highlights, zoom, tilt, occlusion, textured background,
camera shake, markers passing or crossing, look-alike distractors, leaving the frame, the image border, blackout. It reports
the tracked %, wrong positions (more than half a diameter off: identity swaps) and the error. `tests/test_stress.py` pins the
robust-mode results and the MATLAB-mode ones.

`tools/realcheck.py` needs no ground truth: it compares the tracked positions with the disc-fit centre on every 5th frame. It
showed that MATLAB's Anchored rule lets the current template drift up to a quarter of a marker diameter on the lab's delta
video4 (Camera 2); robust mode halves that.

Known limits in both modes: two identical markers that overlap exactly in the image can swap identities (flagged as
collisions), and a half-covered marker or a look-alike within ~1.3 diameters can bias the position by a few pixels.

## Layout

```
stereotrack/core/   Qt-free translation of the MATLAB pipeline (tracker, stereo, exports, analyses, calibration)
stereotrack/gui/    PySide6 + pyqtgraph desktop app
stereotrack/cli.py  headless: run / import-matlab / reconstruct / summary
tests/              unit, synthetic, frame-exact video, MATLAB parity and offscreen GUI tests (pytest, pytest-qt)
packaging/          PyInstaller spec, Inno Setup script, build.ps1, icon
```
