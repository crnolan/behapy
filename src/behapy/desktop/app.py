"""The main window of the desktop app: preprocessing and event
extraction, each in a tab, on one project."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from behapy.workbench import JobPool

from .analysis import AnalysisWindow
from .icon import app_icon
from .window import PreprocessWindow

__all__ = ["MainWindow"]


class MainWindow(QtWidgets.QMainWindow):
    """The preprocessing window and the event extraction window as two
    tabs. Opening a project in one opens it in the other, and the event
    extraction tab reads the project again when it is shown, so that a
    derivative that was just preprocessed is there.

    Args:
        root: The project folder to open, or None.
        preview_pool, batch_pool, analysis_pool: The pools of the two
            windows (``PreprocessWindow`` and ``AnalysisWindow``); None
            makes one of a worker each, closed with the window.
    """

    def __init__(self, root=None, *, preview_pool: JobPool | None = None,
                 batch_pool: JobPool | None = None, analysis_pool: JobPool | None = None):
        super().__init__()
        self.setWindowTitle("behapy")
        self.setWindowIcon(app_icon())
        self.preprocess = PreprocessWindow(preview_pool=preview_pool, batch_pool=batch_pool)
        self.analysis = AnalysisWindow(pool=analysis_pool)
        self.tabs = QtWidgets.QTabWidget()
        for window, title in ((self.preprocess, "Preprocessing"), (self.analysis, "Event extraction")):
            window.setWindowFlags(QtCore.Qt.WindowType.Widget)
            self.tabs.addTab(window, title)
        self.setCentralWidget(self.tabs)
        self.preprocess.projectOpened.connect(self._opened_in_preprocess)
        self.analysis.projectOpened.connect(self._opened_in_analysis)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.resize(1500, 950)
        if root is not None:
            self.preprocess.open_project(root)

    def _opened_in_preprocess(self, root: str) -> None:
        if str(self.analysis.root) != root:
            self.analysis.open_project(root)
        self.setWindowTitle(f"behapy: {root}")

    def _opened_in_analysis(self, root: str) -> None:
        session = self.preprocess.session
        if session is None or str(session.dataset.root) != root:
            self.preprocess.open_project(root)
        self.setWindowTitle(f"behapy: {root}")

    def _tab_changed(self, index: int) -> None:
        if self.tabs.widget(index) is self.analysis:
            self.analysis.refresh()

    def closeEvent(self, event) -> None:
        self.preprocess.close()
        self.analysis.close()
        super().closeEvent(event)
