"""Locating bundled documentation (works from source and from the installed app)."""
from __future__ import annotations

import os
import sys


def resource_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)), "docs")
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs")


def guide_path() -> str:
    d = resource_dir()
    for name in ("USER_GUIDE.html", "USER_GUIDE.md"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return d
