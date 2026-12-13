"""The desktop app of behapy: a Qt window on the workbench.

``python -m behapy.desktop [root]`` opens the app on a project folder:
the import window (``ImportWindow``), the preprocessing window
(``PreprocessWindow``) and the event extraction window
(``AnalysisWindow``) as three tabs of one window (``MainWindow``).
It needs PySide6 and pyqtgraph. The app is a client of
``behapy.workbench`` and of the public API of behapy: it reads and
writes every file of the project through ``Dataset`` (an export writes
into a folder the person chooses), and the long calls run in worker
processes.
"""

from __future__ import annotations

import argparse
import logging
import sys

__all__ = ["AnalysisWindow", "ImportWindow", "MainWindow", "PreprocessWindow", "TraceView", "main"]

# the windows import Qt, which ``main`` reports missing with the
# command that installs it, so they are imported when first asked for
_LAZY = {
    "AnalysisWindow": "analysis",
    "ImportWindow": "importing",
    "MainWindow": "app",
    "PreprocessWindow": "window",
    "TraceView": "trace",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="behapy desktop",
        description="Open the desktop app of behapy on a project folder.",
    )
    parser.add_argument("root", nargs="?", default=None, help="the project folder")
    return parser


def main(argv=None) -> int:
    """Open the app; returns the exit status."""
    args = _parser().parse_args(argv)
    try:
        import pyqtgraph as pg
        from PySide6 import QtWidgets
    except ImportError as e:
        print(
            f"The desktop app needs PySide6 and pyqtgraph ({e}). "
            'Install them with: pip install "behapy[desktop]"',
            file=sys.stderr,
        )
        return 1
    from .app import MainWindow
    from .icon import app_icon, set_app_id

    logging.getLogger("behapy").setLevel(logging.INFO)
    logging.captureWarnings(True)
    set_app_id()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("behapy")
    app.setWindowIcon(app_icon())
    pg.setConfigOptions(antialias=False)
    window = MainWindow(args.root)
    window.show()
    return app.exec()
