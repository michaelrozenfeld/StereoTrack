"""Crash diagnostics: a rotating log, Qt messages in the log, Python tracebacks
for native crashes, and detection of an unexpected exit on the next start.

Files in %LOCALAPPDATA%\\StereoTrack\\logs:
  stereotrack.log   application log (rotates at 2 MB, 5 files kept)
  crash.log         tracebacks written by faulthandler when the process dies
  session.lock      present while the app runs; left behind by a crash
"""
from __future__ import annotations

import datetime as _dt
import faulthandler
import logging
import logging.handlers
import os
import sys
import threading

log = logging.getLogger("stereotrack")
_crash_file = None


def log_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    d = os.path.join(base, "StereoTrack", "logs")
    os.makedirs(d, exist_ok=True)
    return d


def log_path() -> str:
    return os.path.join(log_dir(), "stereotrack.log")


def setup(version: str) -> str | None:
    """Start logging and crash capture. Returns a description of the previous
    session's unexpected exit, or None if it ended normally."""
    global _crash_file
    d = log_dir()
    h = logging.handlers.RotatingFileHandler(log_path(), maxBytes=2_000_000, backupCount=5, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(x, logging.handlers.RotatingFileHandler) for x in root.handlers):
        root.addHandler(h)

    previous = _previous_session(d)
    _crash_file = open(os.path.join(d, "crash.log"), "a", encoding="utf-8")
    _crash_file.write(f"\n=== session {os.getpid()} started {_dt.datetime.now():%Y-%m-%d %H:%M:%S}, StereoTrack {version} ===\n")
    _crash_file.flush()
    faulthandler.enable(file=_crash_file, all_threads=True)
    with open(os.path.join(d, "session.lock"), "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()} {_dt.datetime.now().isoformat(timespec='seconds')}\n")

    def thread_hook(args):
        log.error("uncaught exception in thread %s", args.thread.name if args.thread else "?",
                  exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    threading.excepthook = thread_hook
    _install_qt_handler()
    log.info("StereoTrack %s started (Python %s, %s)", version, sys.version.split()[0], sys.platform)
    if previous:
        log.warning("previous session ended unexpectedly: %s", previous)
    return previous


def clean_exit():
    """Called when the app quits normally."""
    log.info("StereoTrack closed normally")
    try:
        os.remove(os.path.join(log_dir(), "session.lock"))
    except OSError:
        pass
    if _crash_file is not None:
        faulthandler.disable()
        _crash_file.write(f"=== session {os.getpid()} closed normally ===\n")
        _crash_file.close()


def _previous_session(d: str) -> str | None:
    lock = os.path.join(d, "session.lock")
    if not os.path.isfile(lock):
        return None
    try:
        started = open(lock, encoding="utf-8").read().strip()
    except OSError:
        started = "?"
    detail = ""
    try:
        lines = open(os.path.join(d, "crash.log"), encoding="utf-8", errors="replace").read().splitlines()
        i = max((k for k, l in enumerate(lines) if l.startswith("=== session")), default=0)
        tail = [l for l in lines[i + 1:] if l.strip()]
        if tail:
            detail = "\n".join(tail[:25])
    except OSError:
        pass
    try:
        logs = open(log_path(), encoding="utf-8", errors="replace").read().splitlines()
        fatal = [l for l in logs[-200:] if "FATAL" in l or "CRITICAL" in l]
        if fatal:
            detail = (fatal[-1] + "\n" + detail).strip()
    except OSError:
        pass
    os.remove(lock)
    return f"session started {started}" + (f"\n{detail}" if detail else "")


def _install_qt_handler():
    from PySide6.QtCore import QtMsgType, qInstallMessageHandler
    levels = {QtMsgType.QtDebugMsg: logging.DEBUG, QtMsgType.QtInfoMsg: logging.INFO,
              QtMsgType.QtWarningMsg: logging.WARNING, QtMsgType.QtCriticalMsg: logging.ERROR,
              QtMsgType.QtFatalMsg: logging.CRITICAL}
    ignore = ("propagateSizeHints",)

    def handler(mode, ctx, msg):
        if any(s in msg for s in ignore):
            return
        lvl = levels.get(mode, logging.WARNING)
        log.log(lvl, "Qt: %s", msg)
        if mode == QtMsgType.QtFatalMsg:
            for h in logging.getLogger().handlers:
                h.flush()
            if _crash_file is not None:
                _crash_file.write(f"Qt fatal error: {msg}\n")
                _crash_file.flush()
    qInstallMessageHandler(handler)
