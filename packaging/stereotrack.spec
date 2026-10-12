# PyInstaller spec: one folder with StereoTrack.exe (GUI) and stereotrack-cli.exe (console).
# Build:  pyinstaller packaging/stereotrack.spec --noconfirm   (from the project root)
import os
from PyInstaller.utils.hooks import collect_all

root = os.path.abspath(os.path.join(SPECPATH, ".."))
datas = [(os.path.join(root, "docs"), "docs")]
binaries, hiddenimports = [], []
for pkg in ("matio", "av"):              # MATLAB objects in .mat files; frame-exact video decoding
    d, b, h = collect_all(pkg)
    datas += d; binaries += b; hiddenimports += h
excludes = ["tkinter", "PyQt5", "PyQt6", "PySide2", "IPython", "jupyter", "notebook", "pytest", "sphinx",
            "pyqtgraph.opengl", "pyqtgraph.examples", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets",
            "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtCharts"]

def analysis(script):
    return Analysis([os.path.join(SPECPATH, script)], pathex=[root], binaries=binaries, datas=datas,
                    hiddenimports=hiddenimports, excludes=excludes, noarchive=False)

a_gui = analysis("launch_gui.py")
a_cli = analysis("launch_cli.py")
icon = os.path.join(SPECPATH, "stereotrack.ico")
exe_gui = EXE(PYZ(a_gui.pure), a_gui.scripts, [], exclude_binaries=True, name="StereoTrack", console=False,
              icon=icon, version=None, upx=False)
exe_cli = EXE(PYZ(a_cli.pure), a_cli.scripts, [], exclude_binaries=True, name="stereotrack-cli", console=True,
              icon=icon, upx=False)
coll = COLLECT(exe_gui, a_gui.binaries, a_gui.datas, exe_cli, a_cli.binaries, a_cli.datas,
               strip=False, upx=False, name="StereoTrack")
