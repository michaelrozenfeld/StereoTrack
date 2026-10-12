import sys

from stereotrack.gui.app import run_gui

sys.exit(run_gui(sys.argv[1] if len(sys.argv) > 1 else None))
