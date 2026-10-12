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
| Synthetic known-answer tests | RMS < 0.06 px, no pixel locking, no identity swaps, reacquisition on the reappearing frame, scale following |

The remaining tracking differences come from the video decoder: MATLAB's and FFmpeg's YUV→RGB conversions differ by a
gain of 1.0056 and an offset of 0.8 grey levels (0.5 grey-level residual). NCC ignores gain and offset, so positions agree to
hundredths of a pixel, but a decision sitting exactly on a threshold (a peak of 0.702 vs 0.699 against `nccMin` 0.7, or
two template scales within 0.00005 NCC of each other) can go either way.

## Layout

```
stereotrack/core/   Qt-free translation of the MATLAB pipeline (tracker, stereo, exports, analyses, calibration)
stereotrack/gui/    PySide6 + pyqtgraph desktop app
stereotrack/cli.py  headless: run / import-matlab / reconstruct / summary
tests/              unit, synthetic, frame-exact video, MATLAB parity and offscreen GUI tests (pytest, pytest-qt)
packaging/          PyInstaller spec, Inno Setup script, build.ps1, icon
```
