"""The icon of the app: the behapy logo in the title bar and the taskbar.

``app_icon()`` is the icon, made of the PNGs of 16 to 512 px that the
package holds in ``resources/``, so that each place that draws it takes
the size it needs. ``main`` gives it to the application, and
``MainWindow`` to itself, so that a window made without ``main`` has it
too. On Windows the taskbar shows the icon of the program that runs the
process, python.exe, unless the process names its own app:
``set_app_id()`` names it, before the application is made.
"""

from __future__ import annotations

import sys
from importlib.resources import as_file, files

from PySide6 import QtGui

__all__ = ["APP_ID", "ICON_SIZES", "app_icon", "set_app_id"]

# the app of the process on Windows, by which the taskbar groups its
# windows and takes their icon
APP_ID = "behapy.desktop"
# the sizes in px of the PNGs of the icon in resources/
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)


def app_icon() -> QtGui.QIcon:
    """The behapy logo as the icon of a window or of the app.

    It reads the app's own icon from the package, never a file of a
    project, and needs a ``QGuiApplication``.

    Returns:
        An icon with a pixmap of each size of ``ICON_SIZES``.
    """
    icon = QtGui.QIcon()
    resources = files("behapy.desktop") / "resources"
    for size in ICON_SIZES:
        # as_file gives a path also when the package is in an archive;
        # addFile without a size reads the file before it is let go
        with as_file(resources / f"behapy-icon-{size}.png") as path:
            icon.addFile(str(path))
    return icon


def set_app_id() -> None:
    """Name the process as the app behapy on Windows, so that the
    taskbar shows the icon of its windows and not that of python.exe.
    Call it before the ``QApplication`` is made. Elsewhere, or when
    Windows has no such call, it does nothing."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except (AttributeError, OSError):
        pass
