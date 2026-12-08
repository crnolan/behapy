"""The desktop app of behapy: a Qt window on the workbench.

``python -m behapy.desktop [root]`` opens the preprocessing window
(``PreprocessWindow``) on a project folder. It needs PySide6 and
pyqtgraph. The app is a client of ``behapy.workbench`` and of the public
API of behapy: it reads and writes every file through ``Dataset``, and
the long calls run in worker processes.
"""

from __future__ import annotations

import argparse
import logging
import sys

__all__ = ["PreprocessWindow", "TraceView", "main"]


def __getattr__(name):
    # the window and the trace view import Qt, which ``main`` reports
    # missing with the command that installs it
    if name == "PreprocessWindow":
        from .window import PreprocessWindow
        return PreprocessWindow
    if name == "TraceView":
        from .trace import TraceView
        return TraceView
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="behapy desktop",
        description="Open the desktop app of behapy on a project folder.",
    )
    parser.add_argument("root", nargs="?", default=None, help="the project folder")
    return parser


def main(argv=None) -> int:
    """Open the preprocessing window; returns the exit status."""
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
    from .window import PreprocessWindow

    logging.getLogger("behapy").setLevel(logging.INFO)
    logging.captureWarnings(True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("behapy")
    pg.setConfigOptions(antialias=False)
    window = PreprocessWindow(args.root)
    window.show()
    return app.exec()
