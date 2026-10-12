# StereoTrack: vision, UX and roadmap

StereoTrack packages the lab's validated MATLAB template-matching tracker
(`TM_Step1_Setup.m`, `TM_Step2_RunAll.m`, `TM_Step3_VolumeDeviation.m`) and its
companion scripts (`reconstruct3D_stereoReconstruct_mk04.m`,
`Known_Motion_Verification.m`, `analyzeTrackingNoise.m`,
`Compare_Manual_vs_TM.m`) into one installable desktop application. It needs no
MATLAB licence.

> **One sentence:** load one or two synchronized videos, click the points you
> care about, and get sub-pixel 2D tracks and millimetre 3D trajectories, with
> every frame accounted for.

---

## 1. What the MATLAB programs do (and how they fit together)

```
            ┌──────────────── once per camera ───────────────┐
 video ───► │ TM_Step1_Setup   click points → disc-fit snap   │──► TMConfig_CamN.mat
            │                  epipolar check (2nd camera)    │     (templates, xy, params)
            │                  tuning window (live preview)   │
            └─────────────────────────────────────────────────┘
                                   │ both configs + stereoParameters.mat
                                   ▼
            ┌──────────────── TM_Step2_RunAll ────────────────┐
            │ track every frame (predict → search → NCC with  │──► ProAnalystTXT_raw/*.txt
            │ original+current template at 3 scales → subpixel │──► TMResults.mat
            │ → accept/reject → recover) ; gap fill copy ;     │──► RunSummary.txt, QC_*.png
            │ epipolar + reprojection checks ; overlay videos  │──► *_trackingOverlay.mp4, FlaggedSegments.mp4
            └─────────────────────────────────────────────────┘
                 │                       │                         │
                 ▼                       ▼                         ▼
     mk04 (3D reconstruction)   Step3 (EE centroid, normal,   Step4 Known motion (rest
     Y→−Y, rotation, CSV/MAT    tilt deviation, alphaShape    detection, measured vs
                                workspace volume)             commanded distance, sync)
                 ▲
     Compare_Manual_vs_TM (TM vs ProAnalyst: offset, Bland-Altman, precision, 3D)
     analyzeTrackingNoise (detrended FFT noise spectrum of one track)
```

Key algorithm facts that must survive the port unchanged (they are what the
lab validated):

| Stage | Behaviour |
|---|---|
| Click snap | Dark antialiased disc, diameters 0.8–1.2 D, thin background ring (15 % of d), best *interior* local max within D/4, NCC ≥ 0.6 else offer "natural feature". |
| Template | S = 2·round(d(1+2·pad)/2)+1, sub-pixel anchor; refuses zero-contrast templates. |
| Predict | Constant velocity from the last two accepted positions; window half-size grows linearly to 2× over `maxCoast` frames. |
| Two passes | Points found last frame first; coasting points second, with the new positions masked out (exclusion radius d/2). |
| Lost point | After `maxCoast` frames, the prediction follows the mean motion of the points tracked since (rigid translating body). |
| Matching | Anchored = original template at scales s·1.02^(−1,0,1) (clamped 0.5–2) + current template; original wins when confident. |
| Sub-pixel | Gaussian (parabola through logs), parabolic fallback, clamped ±0.5 px. |
| Reject | outside frame (7) → search edge (5) → low NCC (3) → ambiguous margin (4); collision (6) after all points; keep-but-review: jump (1), reacquired (2). |
| Template refresh | Current template re-cut only while it matches at NCC ≥ 0.9 (Anchored) or every frame ("Every frame"). |
| Stereo | Epipolar distance on undistorted points (mean of both images); reprojection via `triangulate` on raw pixels (as mk04); reprojection flag needs ≥ 3 consecutive frames. |
| Export | ProAnalyst TXT byte layout (11 header lines, CRLF, `%9d,  %e,  %e,  %e`), frame 0 = first video frame, NaN = not found. |
| 3D frame | triangulate(raw px) → Y → −Y → output rotation (default −90° about X). |

---

## 2. Who uses it

| Persona | Needs | Design response |
|---|---|---|
| **Lab member, first time** (no MATLAB, no CV background) | Get a trajectory out of two videos without reading a manual. | Guided 7-step flow, sensible defaults, plain-language warnings with "what to do". |
| **Experienced lab user** | Same numbers as the MATLAB pipeline, ProAnalyst-compatible files, control of every parameter. | Parity-tested core, all MATLAB parameters under *Advanced*, MATLAB-compatible exports (`TMResults.mat`, TXT). |
| **Someone outside the lab** ("track whatever") | A single camera and a ruler, or a different robot, no stereo calibration at hand. | 2D-only mode, any number of points, natural features, built-in checkerboard/ChArUco calibration, configurable lost-point recovery (rigid vs independent). |

---

## 3. Design principles

1. **A gap is better than a guess.** Every rejected frame is NaN with a reason
   code, shown in a colour strip and counted. Nothing is smoothed unless the user
   explicitly exports the gap-filled copy.
2. **What you preview is what you get.** The tuning view runs the exact
   production tracker up to the frame shown.
3. **Progressive disclosure.** Each screen shows 1–3 decisions. Everything else
   lives behind an **Advanced** expander with its default visible.
4. **Explain, don't just report.** Each warning says what it means and what to
   do ("Epipolar distance 67 px on every frame → the calibration doesn't match
   these cameras. Recalibrate.").
5. **Faithful and verifiable.** The core is a line-by-line translation of the
   MATLAB functions, with a parity test against the lab's stored `TMResults.mat`.
6. **Interoperable.** It reads MATLAB `stereoParameters` `.mat` files and
   ProAnalyst TXT, and writes TXT, CSV, a MATLAB-compatible `TMResults.mat` and
   MP4 overlays, so existing scripts (mk04, mk05, overlay3Dfigures) keep working.
7. **Never lose work.** Projects autosave. Every run goes to a new timestamped
   folder.

---

## 4. Information architecture

A **Project** (`*.stproj`, JSON, plus a folder) holds:

```
Project
 ├─ Cameras (1 or 2): video path, true record rate, frame count, size
 ├─ Calibration (optional for 1 camera): source file + embedded parameters (portable)
 ├─ Points: name, colour, per camera {xy, type marker|feature, size, disc NCC, epipolar}
 ├─ Tracking settings (shared, or per camera under Advanced)
 └─ Runs/  Run_<timestamp>/  results.npz + run.json + exports + analyses/
```

Navigation is a left **step rail** with status ticks. Steps unlock in order but
can be revisited at any time:

```
 ① Videos  →  ② Calibration  →  ③ Points  →  ④ Preview & tune  →  ⑤ Track  →  ⑥ Results  →  ⑦ Analyze
```

---

## 5. Screens

### Start screen
```
┌───────────────────────────────────────────────────────────────┐
│  StereoTrack                                                  │
│  [ + New project ]   [ Open project… ]                        │
│  Recent:  10mm stage round 2      S:\LAB\…   2026-10-10        │
│           Delta video4            S:\LAB\…   2026-10-09        │
│  ─────────────────────────────────────────────────────────────│
│  Import:  [ MATLAB TMConfig/TMResults… ]  [ Open a run folder… ]│
└───────────────────────────────────────────────────────────────┘
```
*New project* asks for a name and a location (default: next to the videos).

### ① Videos
- Drop zone / *Add video…* for **Camera 1** and **Camera 2**. Swap button.
  *Single camera (2D only)* toggle.
- Camera guessed from `cam1`/`cam2` in the file name (as Step 1 does).
- Per video: thumbnail, resolution, frames, reported fps.
- **Record rate (Hz)**, prefilled with the reported fps and a hint: "the true
  capture rate, not the mp4 playback rate; it only scales time".
- Checks: frame counts differ → warning (frame k pairs with frame k); sizes
  differ → info.
- *Advanced:* frame range to analyse (start/end frame).

### ② Calibration (2 cameras)
- Choices: **Load calibration file** (MATLAB `.mat` with a `stereoParameters`
  variable, or a StereoTrack `.json`), or **Calibrate now…** (wizard), or
  **Skip (2D only)**.
- Summary card: units, baseline (mm), image size match, reprojection error if
  known, focal lengths.
- Check: calibration image size ≠ video size → blocking warning.
- *Advanced:* 3D output frame (flip Y and rotation axis/angle; default
  X −90°, as mk04).

**Calibration wizard** (Tools menu, or from this step): pick image folders or a
video per camera, board type (checkerboard or ChArUco), inner-corner counts,
square size (and marker size and dictionary for ChArUco). It detects boards,
shows the pairs it used, calibrates each camera, then the pair, reports the
errors and saves a `.json`.

### ③ Points
```
┌ Camera 1 ┬ Camera 2 ┐                         ┌ Points ──────────────────┐
│                     │   (first frame, zoom/pan)│ ● hornA   marker 45 px  ✓│
│     ● hornA         │                          │ ● hornB   marker 44 px  ✓│
│          ● hornB    │                          │ ○ hornC   (click it)     │
│   ○ next: hornC     │                          │ [+ Add point] [Rename]   │
│                     │                          │ Approx. marker size [45] │
└─────────────────────┘                          │ ▸ Advanced               │
                                                 └──────────────────────────┘
```
- Points are defined once by name; you click each in Camera 1, then in Camera 2.
  The panel tells you which point to click next.
- A click snaps to the marker centre (disc fit). The circle and measured
  diameter are drawn. With no marker near the click, a small dialog offers
  **Track as natural feature** (template size spinner) or **Click again**.
- Camera 2 with a calibration: a dashed epipolar line for the current point.
  After the click, its distance is shown. If it is over 2 px but within 20 % of
  the diameter: **Move onto line / Keep / Click again**. Further than that: an
  explanation, and the point is never moved.
- Drag a placed point to re-click it. Delete or rename from the list. Changing
  the order is a drag in the list, and it applies to both cameras.
- *Advanced:* the disc-fit acceptance threshold (0.6) and the snap radius (D/4).

### ④ Preview & tune
```
┌──────────────────────── video (camera tabs) ────────────────┐┌ Settings ─────────────┐
│ yellow = search window, cyan = template at match,            ││ Search area  ▮▮▮▯▯ 0.4×D│
│ coloured trails, labels "hornA  NCC 0.99  tracked"           ││ Strictness   ▮▮▮▯▯ 0.70 │
│                                                              ││ ▸ Advanced (all params)│
├──────────────────────────────────────────────────────────────┤├ Correlation surface ──┤
│ ◀ ▶  frame 295/1997  ███████▒▒▒░░░░░ (flag colour strip)     ││  [heatmap] hornA ▾     │
│ ⚠ hornA and hornC come 31 px apart (< 2× search half-size)   ││ peak 0.995 margin 0.42 │
└──────────────────────────────────────────────────────────────┘└───────────────────────┘
                                                   [ Looks good → Track ]
```
- Scrubbing runs the real tracker up to that frame, resuming from checkpoints
  every 25 frames (as Step 1 does) in a background thread, with a progress
  sliver.
- A colour strip under the timeline shows each point's flag history over the
  frames previewed so far. Click a red segment to jump to it. *Next problem*
  jumps to the next flagged frame.
- **Basic controls:** *Search area* (half-size in marker diameters, shown in px
  too) and *Strictness* (min peak NCC).
- **Advanced:** min peak margin, max coast frames, template update (Anchored /
  Fixed / Every frame), sub-pixel fit, template padding, scale step,
  current-template refresh NCC (fixed at 0.9 in MATLAB, now visible),
  collision/exclusion distance (0.5 D), lost-point recovery (*Points move
  together* = MATLAB, or *Independent points*), per-camera settings.
  *Restore defaults* button.

### ⑤ Track
- Summary of what will happen (cameras, points, frames, estimated time).
- Options: **Overlay videos** (on, off), **Flagged-frames video** (on).
- *Advanced:* TXT export Raw or Gap-filled, longest gap filled (5), epipolar
  flag (5 px), reprojection flag (2 px, sustained 3 frames), flagged-video cap
  (1500 frames).
- **Start**: both cameras track in parallel with per-camera progress, ETA and a
  live thumbnail. **Cancel** is safe. On completion it goes to Results.

### ⑥ Results
```
┌ Overview ─────────────────────────────────────────────────────────────────┐
│  Tracked 99.8 %   Gaps 4   Flags 12   Epipolar median 1.1 px   ⚠ 1 warning │
│  ┌ per point × camera table: rate, longest gap, NCC median/min, template use ┐│
│  ⚠ hornB: median epipolar 4.8 px > 5 px …  → What to do: …                   │
└────────────────────────────────────────────────────────────────────────────┘
Tabs:  Review video │ 2D tracks │ Quality (NCC, template source, flags) │ Stereo (epipolar, reprojection) │ 3D
```
- **Review video**: both cameras side by side with overlays, flag strip, *next
  flagged frame*. It replaces watching `FlaggedSegments.mp4`, and the MP4 files
  are still written.
- **3D**: interactive 3D trajectories, X/Y/Z against time, plan views (the
  mk04 figures).
- **Export…**: ProAnalyst TXT (raw or filled), 3D CSV (mk04 columns), full
  per-frame CSV, `TMResults.mat` (MATLAB-compatible), figures (PNG), *Open run
  folder*.

### ⑦ Analyze
One card per analysis. Each runs on the current run and writes into
`Run_…/analyses/<name>_<timestamp>/`:

| Card | From | Inputs (Basic) | Advanced |
|---|---|---|---|
| **Rigid body / end effector** | Step 3 / mk05 | the three points | reference (initial N frames, or X/Y/Z), alpha radius (or automatic), arrow length, overlay videos |
| **Known-motion check** | Step 4 | points, commanded distance(s) | manual rest ranges, smoothing, minimum rest, threshold, alternative calibration |
| **Noise spectrum** | analyzeTrackingNoise | point, camera | trend window, px/mm |
| **Compare with another tracker** | Compare_Manual_vs_TM | the other tracker's Cam1/Cam2 TXT | start/end windows, jitter window, max lag, operator times |

Each card shows its key result inline (for example "Average tilt 5.08°, peak
14.70° @ frame 321, volume 520.5 mm³") with the plots, a summary text and file
links.

---

## 6. UX details

- **Keyboard:** ←/→ frame, Shift+←/→ ±10, Page Up/Down ±100, N next flagged,
  Ctrl+S save, Ctrl+O open, F fit view, wheel zoom, middle-drag pan.
- **Tooltips:** every parameter has a one-line tooltip taken from the README
  ("Raise it when…/Lower it when…").
- **Validation:** inline, never blocking without explanation. Names must be
  unique identifiers and must not contain camera tokens (`cam1`…), as mk04
  requires.
- **Long operations:** always in a worker thread with progress and cancel. The
  UI never freezes.
- **Errors:** caught, explained in plain language, with details collapsed;
  logged to `%LOCALAPPDATA%\StereoTrack\logs`.
- **Moved files:** a project with a missing video asks to locate it, then also
  tries the project folder (as `resolveVideo` did).
- **Long paths:** output folders are kept short, and overlay writing warns
  before Windows' 260-character limit.
- **Theme:** dark (video-friendly) Fusion palette with a single accent colour.
  Point colours are consistent across every view.

---

## 7. Architecture

```
stereotrack/
  core/            # pure Python, no Qt: the MATLAB translation
    video.py        FrameSource (sequential + accurate seek, MATLAB-exact rgb→gray)
    imgproc.py      gray patch, MATLAB-compatible imresize (bicubic+antialias), imregionalmax
    ncc.py          match_template (cv2 TM_CCOEFF_NORMED == normxcorr2 'valid'), subpixel
    discfit.py      fit_disc (click snap)
    tracker.py      config/state dataclasses, track_frame, match_point, failure codes
    calibration.py  StereoCalibration: load .mat (MCOS via mat-io) / .json, undistort,
                    fundamental matrix, triangulate (MATLAB DLT), projection
    stereo.py       epipolar distance, reprojection, line for display, move-onto-line
    gapfill.py      fillmissing('spline','MaxGap') equivalent
    proanalyst.py   read/write ProAnalyst TXT
    pipeline.py     run_tracking(project) → Results (cameras in parallel threads)
    results.py      Results container, save/load npz, CSV, TMResults.mat export
    summary.py      RunSummary.txt (same content as Step 2)
    overlays.py     tracking overlay, flagged-segment, normal overlay videos
    qcplots.py      QC figures (matplotlib, Agg)
    reconstruct.py  mk04: 3D table, coordinate frame
    rigidbody.py    Step 3: centroid, normal, deviation, alpha-shape volume
    alphashape.py   3-D alpha shape volume (Delaunay + circumradius), criticalAlpha
    knownmotion.py  Step 4
    noise.py        noise spectrum
    compare.py      Compare_Manual_vs_TM
    calibrate.py    OpenCV checkerboard/ChArUco stereo calibration
    project.py      Project model, (de)serialization, MATLAB TMConfig import
  gui/              # PySide6 + pyqtgraph
  cli.py            # headless: stereotrack run|export|analyze
tests/              # unit + synthetic (known answers) + MATLAB parity
packaging/          # PyInstaller spec, Inno Setup script, build.ps1
```

**Stack:** Python 3.13, NumPy, SciPy, OpenCV, PySide6 (Qt 6, LGPL),
pyqtgraph (fast image and plot views), matplotlib (report figures), mat-io
(MATLAB objects in `.mat`). Packaged with PyInstaller (one folder) and an Inno
Setup installer (Start menu, `.stproj` association, uninstaller).

**Conventions kept from MATLAB:** pixel coordinates `[x y]` with the top-left
pixel centre at (1, 1) everywhere in the core (the calibration's convention).
Arrays are indexed `[row−1, col−1]` only at the image-access boundary. Frame
index 0 = first video frame in all files and the UI. Raw (distorted) pixels
are stored and exported.

---

## 8. Verification plan

1. **Unit tests** for sub-pixel offsets (worked example: a=0.93, b=0.99,
   c=0.97 → +0.254 Gaussian, +0.250 parabolic), NCC against a brute-force
   reference, imresize against known MATLAB output sizes and edge alignment,
   gap filling, and the TXT round trip.
2. **Synthetic video with known answers** (the README section 9 tests): RMS
   error and bias at 12 and 45 px markers, 0.1 px steps with no pixel locking,
   two markers passing without identity swaps, occlusion and reacquisition, size
   change ±30 % with scale following.
3. **MATLAB parity** on the lab's stored runs: re-track
   `Cam1/Cam2_10mm_Round2.mp4` and `cam1/cam2video4.mp4` with the configs inside
   `TMResults.mat`, then compare X/Y, peak NCC, flags and template source
   frame by frame. The differences come only from the video decoder's colour
   conversion (measured: gain 1.0056, offset 0.8 grey levels, residual 0.5 grey
   levels).
4. **Stereo parity:** epipolar and reprojection errors against the values
   stored in `TMResults.mat` (same calibration). 3D against mk04's CSV for the
   manual tracks.
5. **Analysis parity:** Step 3 deviation and volume against the stored
   `VOLandDEV` results. Compare and Known-motion against their stored summaries.

---

## 9. Roadmap

| Phase | Deliverable | Status |
|---|---|---|
| 0 | Analysis of the MATLAB programs and documents; this vision | ✅ |
| 1 | Core port: tracker, disc fit, stereo, gap fill, TXT, results; unit + synthetic tests |✅ |
| 2 | MATLAB parity runs on both lab datasets |✅ |
| 3 | Pipeline: parallel run, summary, QC plots, overlay and flagged videos, exports, CLI |✅ |
| 4 | Analyses: mk04 3D, rigid body (Step 3), known motion, noise, compare |✅ |
| 5 | GUI: project model, step rail, videos, calibration, points, preview and tune, track, results, analyze |✅ |
| 6 | Calibration wizard (checkerboard and ChArUco) |✅ |
| 7 | Packaging: PyInstaller build, Inno Setup installer, user guide | ✅ app folder built; installer script ready (needs Inno Setup to compile) |
| Later | Option to prefer the current template when the original only just passes (found in parity testing, section 1); calibration wizard tested on real board images; manual correction (fix a point, re-track from there); camera sync offset; rotation search for asymmetric features; >2 cameras; GPU or FFT batching; Linux/macOS builds | |
