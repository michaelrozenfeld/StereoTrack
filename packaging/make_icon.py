"""Render the app icon (drawn in code) to packaging/stereotrack.ico and .png."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stereotrack.gui.icon import render  # noqa: E402

app = QGuiApplication(sys.argv)
here = os.path.dirname(os.path.abspath(__file__))
png = os.path.join(here, "stereotrack.png")
render(256).save(png)
Image.open(png).save(os.path.join(here, "stereotrack.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print("icon written")
