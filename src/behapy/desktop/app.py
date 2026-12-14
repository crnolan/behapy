"""The main window of the desktop app: import, preprocessing and event
extraction, each in a tab, on one project."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from behapy.workbench import JobPool

from .analysis import AnalysisWindow
from .icon import app_icon
from .importing import ImportWindow
from .window import PreprocessWindow

__all__ = ["MainWindow"]


class MainWindow(QtWidgets.QMainWindow):
    """The import window, the preprocessing window and the event
    extraction window as three tabs. Opening a project in one opens it in
    the others; the preprocessing tab reads the project again when it is
    shown, so that the recordings just imported are there, and the event
    extraction tab does, so that a derivative that was just preprocessed
    is there (it reads the derivative chosen again only when its files,
    the events files, the rejections or the config changed since it was
    read). With a project, the app opens on the preprocessing tab;
    without one, on the import tab.

    Args:
        root: The project folder to open, or None.
        preview_pool, batch_pool, analysis_pool, import_pool: The pools
            of the windows (``PreprocessWindow``, ``AnalysisWindow`` and
            ``ImportWindow``); None makes one of a worker each, closed
            with the window.
    """

    def __init__(self, root=None, *, preview_pool: JobPool | None = None,
                 batch_pool: JobPool | None = None, analysis_pool: JobPool | None = None,
                 import_pool: JobPool | None = None):
        super().__init__()
        self.setWindowTitle("behapy")
        self.setWindowIcon(app_icon())
        self.importing = ImportWindow(pool=import_pool)
        self.preprocess = PreprocessWindow(preview_pool=preview_pool, batch_pool=batch_pool)
        self.analysis = AnalysisWindow(pool=analysis_pool)
        self.tabs = QtWidgets.QTabWidget()
        for window, title in ((self.importing, "Import"), (self.preprocess, "Preprocessing"),
                              (self.analysis, "Event extraction")):
            window.setWindowFlags(QtCore.Qt.WindowType.Widget)
            self.tabs.addTab(window, title)
        self.setCentralWidget(self.tabs)
        self.importing.projectOpened.connect(self._opened)
        self.preprocess.projectOpened.connect(self._opened)
        self.analysis.projectOpened.connect(self._opened)
        self.importing.preprocessRequested.connect(self._to_preprocessing)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.resize(1500, 950)
        if root is not None:
            self.preprocess.open_project(root)
            self.tabs.setCurrentWidget(self.preprocess)

    def _opened(self, root: str) -> None:
        """A project was opened in one tab: open it in the others."""
        if str(self.importing.root) != root:
            self.importing.open_project(root)
        session = self.preprocess.session
        if session is None or str(session.dataset.root) != root:
            self.preprocess.open_project(root)
        if str(self.analysis.root) != root:
            self.analysis.open_project(root)
        self.setWindowTitle(f"behapy: {root}")

    def _to_preprocessing(self, root: str) -> None:
        self._opened(root)
        self.tabs.setCurrentWidget(self.preprocess)

    def _tab_changed(self, index: int) -> None:
        widget = self.tabs.widget(index)
        if widget is self.analysis:
            # the derivative is read again only when its files changed
            self.analysis.refresh(force=False)
        elif widget is self.preprocess and self.preprocess.session is not None:
            self.preprocess.refresh_status()

    def closeEvent(self, event) -> None:
        self.importing.close()
        self.preprocess.close()
        self.analysis.close()
        super().closeEvent(event)
