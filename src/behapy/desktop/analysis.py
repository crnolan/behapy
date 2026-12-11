"""The event extraction window.

It runs the recipes of ``behapy.workbench`` on a derivative of the
project: the data (a derivative, a signal, ``dff`` or ``z``, and whether
recordings normalised with different methods may be analysed together),
the events recipe (its steps, with the events of each type per
recording after them), the event-related traces (``extract_erts``) and
the templates with the scales of the events (``two_level_fit``). Under
the views, the trace of a recording is drawn with its events and the fit
of the templates shown. A run takes place in a worker process
(``JobPool``), with progress and cancel.
A result is shown in its views, greyed out once the data, the events or
its run form are not those it ran with; it is saved as an analysis of the project
(``derivatives/<name>/``, through ``Dataset.save_analysis``) or exported
to a folder with its recipe and the script that makes it again. The
saved analyses are listed, each marked when the recordings it read have
changed since, and one can be opened again.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, replace

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import Dataset, RecordingId
from behapy.workbench import (
    PROGRESS,
    ErtRecipe,
    EventsRecipe,
    JobPool,
    JobState,
    TemplateRecipe,
    recipe_from_dict,
    recipe_to_dict,
)
from behapy.workbench.recipes import QUANTITIES
from behapy.workbench.summaries import event_counts, template_fit

from . import export as _export
from .recipe_forms import ErtForm, StepDialog, TemplateForm, describe_step
from .theme import error_style, theme
from .views import ErtView, RecordingView, TemplateView
from .widgets import FrameModel, LogPane, QtLogHandler

__all__ = ["AnalysisWindow"]

logger = logging.getLogger(__name__)

_STEP_NAMES = {
    "Relabel": "Rename by a recording level…",
    "FindEvents": "Find events…",
    "CombineTypes": "Combine types into a new one…",
    "SelectTypes": "Keep some types…",
}
_KINDS = {"erts": ErtRecipe, "templates": TemplateRecipe}
POLL_MS = 100


def _fs_of(erts: pd.DataFrame) -> float | None:
    """The sampling rate of traces of ``extract_erts``, from their time
    and offset; None when they have fewer than two samples of an event."""
    if len(erts) < 2:
        return None
    index = erts.index
    times = index.get_level_values("time")
    offsets = index.get_level_values("offset").to_numpy()
    seconds = (times - times[0]).total_seconds().to_numpy()
    steps = offsets - offsets[0]
    usable = steps != 0
    if not usable.any():
        return None
    k = int(np.flatnonzero(usable)[0])
    return float(steps[k] / seconds[k])


def _analysis_rows(dataset) -> pd.DataFrame:
    """A row per saved analysis: its source, the type of its recipe, its
    tables, and whether it is up to date."""
    rows = []
    for name in dataset.analyses() if dataset is not None else ():
        try:
            analysis = dataset.load_analysis(name, tables=False)
            stale = dataset.analysis_is_stale(name)
        except Exception as e:  # an analysis that does not read is listed
            rows.append({"analysis": name, "source": "", "kind": "", "tables": "",
                         "state": f"cannot be read: {e}"})
            continue
        state = "up to date"
        if stale:
            state = f"stale: {len(stale)} changed: " + "; ".join(r.stem for r in stale)
        rows.append({
            "analysis": name,
            "source": analysis.source,
            "kind": (analysis.recipe or {}).get("type", ""),
            "tables": ", ".join(analysis.table_names),
            "state": state,
        })
    return pd.DataFrame(rows, columns=["analysis", "source", "kind", "tables", "state"])


def _windows(recipe, types: list) -> dict | None:
    """The window of each event type in a recipe, in s; None without a
    recipe."""
    if recipe is None:
        return None
    window = recipe.window
    if isinstance(window, dict):
        return {name: tuple(w) for name, w in window.items()}
    fitted = getattr(recipe, "event_types", None) or types
    return {name: tuple(window) for name in fitted}


# what changed since a result drawn ran, in words
_STALE_WHAT = {"data": "data", "events": "events", "form": "run form"}
# the views and the runs of the kinds of results
_RUN_NAMES = {"erts": "traces", "templates": "templates"}


def _duration(seconds: float) -> str:
    """A time to wait, to the minute: "under a minute", "4 min", "2 h 5 min"."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return "under a minute"
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60} min"


def _n(n: int, word: str) -> str:
    """A number of things: 1 recording, 2 recordings."""
    return f"{n} {word}{'' if n == 1 else 's'}"


def _group_state(group: QtWidgets.QTreeWidgetItem) -> None:
    """Check a group of the tree when all of it is checked, partly when some is."""
    states = {group.child(i).checkState(0) for i in range(group.childCount())}
    if states <= {QtCore.Qt.CheckState.Checked}:
        state = QtCore.Qt.CheckState.Checked
    elif QtCore.Qt.CheckState.Checked in states:
        state = QtCore.Qt.CheckState.PartiallyChecked
    else:
        state = QtCore.Qt.CheckState.Unchecked
    group.setCheckState(0, state)


def _fit_info(fit) -> dict:
    """What a ``TemplateFit`` holds besides its tables."""
    info = {
        "pooling": repr(fit.pooling),
        "event types": list(fit.event_types),
        # one window, or the window of each event type
        "window (s)": (
            {name: list(w) for name, w in fit.window.items()}
            if isinstance(fit.window, dict) else list(fit.window)
        ),
        "sampling rate (Hz)": fit.fs,
    }
    if fit.rss is not None:
        info["rss per group"] = {" ".join(map(str, k)) or "all": v for k, v in fit.rss.items()}
    if fit.n_obs is not None:
        info["samples per group"] = {" ".join(map(str, k)) or "all": v for k, v in fit.n_obs.items()}
    if fit.penalties is not None:
        info["penalties (events)"] = fit.penalties
    if fit.cv_error is not None:
        info["cross-validation error"] = fit.cv_error
    return info


class AnalysisWindow(QtWidgets.QMainWindow):
    """The event extraction window of the desktop app.

    Args:
        root: The project folder to open, or None.
        pool: The ``JobPool`` that runs the recipes; None makes one of a
            worker, which the window closes when it closes.

    Signals:
        projectOpened(str): A project was opened; its root.
    """

    projectOpened = QtCore.Signal(str)

    def __init__(self, root=None, *, pool: JobPool | None = None):
        super().__init__()
        self.setWindowTitle("behapy: event extraction")
        self.dataset: Dataset | None = None
        self.derivative = None
        self.steps: list = []
        # the event types of the events files whose events are left out,
        # and the values of the names of the recordings left out, by name
        self.excluded_types: set = set()
        self.excluded_levels: dict = {}
        self._own_pool = pool is None
        self.pool = JobPool(1) if pool is None else pool
        self.job = None
        # (the count, its start, done at its start) of the pace of a run
        self._pace = None
        # what the views show: recipe, tables, the result of a run (None
        # for a saved analysis), the derivative, and the saved name
        self.shown: dict | None = None
        self._log_seen: dict = {}
        self._suggested = None
        # the list of the saved analyses is made in a thread
        self._threads = ThreadPoolExecutor(1, thread_name_prefix="behapy-analyses")
        self._listing = None
        self._list_again = False
        # the recipe of the result drawn in a view, and the name of the
        # derivative it ran on, by kind ("erts", "templates")
        self._drawn: dict = {}
        # the events after the steps (None when a step fails), and what
        # the view of a recording read last: (key, trace, fs) and
        # (derivative, events recipe, events)
        self._events_now = None
        self._view_trace = None
        self._view_events = None
        self._build()
        # a view is greyed out once what its result ran with changes
        self.ert_form.changed.connect(self.update_stale)
        self.template_form.changed.connect(self.update_stale)
        self.signal_box.currentIndexChanged.connect(lambda _: self.update_stale())
        self.quantity_box.currentIndexChanged.connect(lambda _: self.update_stale())
        self.mixed.toggled.connect(lambda _: self.update_stale())
        self.log_handler = QtLogHandler(logging.INFO)
        self.log_handler.emitter.record.connect(self.log.add)
        logging.getLogger("behapy").addHandler(self.log_handler)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(POLL_MS)
        self.resize(1500, 950)
        # the plots follow the light or dark mode of the app
        theme().watch(self)
        theme().changed.connect(self.refresh_colors)
        if root is not None:
            self.open_project(root)

    # ------------------------------------------------------------------
    # Building

    def _build(self) -> None:
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("analysis toolbar")
        self.open_action = toolbar.addAction("Open project…", self._choose_project)
        toolbar.addAction("Read the project again", self.refresh)

        # the left side: the data, the events and the saved analyses, one
        # pane above the other
        self.panes = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.panes.setChildrenCollapsible(False)
        for pane, title in (
            (self._data_tab(), "Data"),
            (self._events_tab(), "Events"),
            (self._saved_tab(), "Saved analyses"),
        ):
            box = QtWidgets.QGroupBox(title)
            box_layout = QtWidgets.QVBoxLayout(box)
            box_layout.setContentsMargins(4, 4, 4, 4)
            box_layout.addWidget(pane)
            self.panes.addWidget(box)
        self.panes.setSizes([300, 480, 200])

        # the right side: the run, the views with the form of each run
        # beside them, saving and export
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        self.state = QtWidgets.QLabel("")
        self.state.setWordWrap(True)
        self.ert_view = ErtView()
        self.template_view = TemplateView()
        self.script = QtWidgets.QPlainTextEdit()
        self.script.setReadOnly(True)
        self.script.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.ert_form = ErtForm()
        self.template_form = TemplateForm()
        self.run_forms: list = []
        self.ert_tab = self._result_tab(self.ert_view, self.ert_form, "erts", "Run the traces")
        self.template_tab = self._result_tab(
            self.template_view, self.template_form, "templates", "Run the templates"
        )
        self.results = QtWidgets.QTabWidget()
        self.results.addTab(self.ert_tab, "Event-related traces")
        self.results.addTab(self.template_tab, "Templates")
        self.results.addTab(self.script, "Script")
        # the forms of the runs fold away, to give the views the width
        self.fold_button = QtWidgets.QToolButton()
        self.fold_button.setCheckable(True)
        self.fold_button.setText("Hide the run forms")
        self.fold_button.toggled.connect(self.fold_forms)
        self.results.setCornerWidget(self.fold_button, QtCore.Qt.Corner.TopRightCorner)
        self.shown_label = QtWidgets.QLabel("Nothing is shown yet.")
        self.shown_label.setWordWrap(True)
        self.name = QtWidgets.QLineEdit()
        self.name.setPlaceholderText("name of the analysis")
        self.name.setToolTip("Saved as derivatives/<name>/ of the project")
        self.overwrite = QtWidgets.QCheckBox("Replace an analysis of that name")
        self.save_button = QtWidgets.QPushButton("Save as an analysis")
        self.save_button.clicked.connect(lambda: self.save_analysis())
        self.format = QtWidgets.QComboBox()
        self.format.addItems(_export.FORMATS)
        self.format.setToolTip("The format of the exported tables")
        self.export_button = QtWidgets.QPushButton("Export…")
        self.export_button.setToolTip(
            "Write the tables, the recipe (recipe.json) and the script that makes "
            "them (script.py) into a folder"
        )
        self.export_button.clicked.connect(lambda: self.export())
        self.save_state = QtWidgets.QLabel("")
        self.save_state.setWordWrap(True)

        right = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(right)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        layout.addWidget(self.state)
        layout.addWidget(self.shown_label)
        self.recording_view = RecordingView()
        self.recording_view.changed.connect(self.update_recording_view)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(self.results)
        split.addWidget(self.recording_view)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([540, 360])
        layout.addWidget(split, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.name, 1)
        row.addWidget(self.overwrite)
        row.addWidget(self.save_button)
        row.addSpacing(20)
        row.addWidget(self.format)
        row.addWidget(self.export_button)
        layout.addLayout(row)
        layout.addWidget(self.save_state)

        main = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        main.addWidget(self.panes)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        main.setSizes([400, 1100])
        self.setCentralWidget(main)

        self.log = LogPane()
        dock = QtWidgets.QDockWidget("Log", self)
        dock.setObjectName("analysis log")
        dock.setWidget(self.log)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        # a few lines of the log, so that the panes and the views have the height
        self.resizeDocks([dock], [110], QtCore.Qt.Orientation.Vertical)
        self._update_actions()

    def refresh_colors(self) -> None:
        """Draw the views again in the colours of the mode of the app."""
        self.ert_view.refresh_colors()
        self.template_view.refresh_colors()
        self.update_stale()
        self.update_recording_view()

    def fold_forms(self, folded: bool) -> None:
        """Hide the forms of the runs beside the views, or show them."""
        for form in self.run_forms:
            form.setVisible(not folded)
        self.fold_button.setText("Show the run forms" if folded else "Hide the run forms")
        if self.fold_button.isChecked() != folded:
            self.fold_button.setChecked(folded)

    def _data_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self.project_label = QtWidgets.QLabel("No project is open.")
        self.project_label.setWordWrap(True)
        layout.addWidget(self.project_label)
        form = QtWidgets.QFormLayout()
        self.derivative_box = QtWidgets.QComboBox()
        self.derivative_box.setToolTip("The derivative of preprocessed recordings to analyse")
        self.derivative_box.currentIndexChanged.connect(lambda _: self.choose_derivative())
        self.signal_box = QtWidgets.QComboBox()
        self.signal_box.currentIndexChanged.connect(lambda _: self._data_changed())
        self.quantity_box = QtWidgets.QComboBox()
        self.quantity_box.addItems(QUANTITIES)
        self.quantity_box.setToolTip("dF/F, or its z-score per recording")
        self.quantity_box.currentIndexChanged.connect(lambda _: self.update_recording_view())
        self.mixed = QtWidgets.QCheckBox("Mix normalisation methods")
        self.mixed.setToolTip("Analyse recordings normalised with different methods together")
        self.mixed.toggled.connect(lambda _: self.check_data())
        form.addRow("Derivative", self.derivative_box)
        form.addRow("Signal", self.signal_box)
        form.addRow("Quantity", self.quantity_box)
        form.addRow("", self.mixed)
        layout.addLayout(form)
        self.data_message = QtWidgets.QLabel("")
        self.data_message.setWordWrap(True)
        layout.addWidget(self.data_message)
        self.recordings_model = FrameModel()
        table = QtWidgets.QTableView()
        table.setModel(self.recordings_model)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setToolTip("Click a recording to draw its trace under the views")
        table.selectionModel().currentRowChanged.connect(
            lambda current, _: self._recording_clicked(current.row())
        )
        self.recordings_table = table
        layout.addWidget(table, 1)
        return tab

    def _events_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        label = QtWidgets.QLabel(
            "What the analysis takes: the event types of the events files, and the "
            "recordings by their names. Uncheck one to leave it out; a recording left "
            "out goes with its events and its data."
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        self.include_tree = QtWidgets.QTreeWidget()
        self.include_tree.setHeaderHidden(True)
        self.include_tree.setToolTip(
            "The event types as the events files name them, before the steps, and the "
            "values of the names of the recordings. A check box of a group checks or "
            "unchecks all of it."
        )
        self.include_tree.itemChanged.connect(self._include_changed)
        # the tree takes most of the room that the pane is given
        layout.addWidget(self.include_tree, 2)
        label = QtWidgets.QLabel("The events kept go through these steps in order.")
        label.setWordWrap(True)
        layout.addWidget(label)
        self.step_list = QtWidgets.QListWidget()
        self.step_list.setToolTip("Double-click a step to edit it")
        self.step_list.itemDoubleClicked.connect(lambda _: self.edit_step())
        layout.addWidget(self.step_list, 1)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QToolButton()
        add.setText("Add a step")
        add.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(add)
        for kind, text in _STEP_NAMES.items():
            menu.addAction(text, lambda kind=kind: self.edit_step(kind=kind))
        add.setMenu(menu)
        row.addWidget(add)
        for text, slot in (
            ("Edit", lambda: self.edit_step()),
            ("Remove", lambda: self.remove_step(self.step_list.currentRow())),
            ("Up", lambda: self.move_step(self.step_list.currentRow(), -1)),
            ("Down", lambda: self.move_step(self.step_list.currentRow(), 1)),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        self.events_message = QtWidgets.QLabel("")
        self.events_message.setWordWrap(True)
        layout.addWidget(self.events_message)
        layout.addWidget(QtWidgets.QLabel("Events per recording and type, after the steps:"))
        self.counts_model = FrameModel()
        table = QtWidgets.QTableView()
        table.setModel(self.counts_model)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        self.counts_table = table
        layout.addWidget(table, 1)
        return tab

    def _result_tab(self, view, form, kind: str, text: str) -> QtWidgets.QWidget:
        """A tab of the results: the view, and the form of its run beside it."""
        # long choices are cut in a narrow form rather than widening it
        for box in form.findChildren(QtWidgets.QComboBox):
            box.setSizeAdjustPolicy(
                QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            box.setMinimumContentsLength(14)
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.addWidget(form)
        button = QtWidgets.QPushButton(text)
        button.clicked.connect(lambda: self.run(kind))
        setattr(self, f"run_{kind}_button", button)
        layout.addWidget(button)
        layout.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(pane)
        self.run_forms.append(scroll)
        # the form is never cut at the side; it scrolls when it is too high
        scroll.setMinimumWidth(
            pane.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
        )
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(view)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setSizes([800, 300])
        return split

    def _saved_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        label = QtWidgets.QLabel(
            "The analyses saved in the project. One is stale when the recordings "
            "it read have changed since it was saved."
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        self.analyses_model = FrameModel()
        table = QtWidgets.QTableView()
        table.setModel(self.analyses_model)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.doubleClicked.connect(lambda index: self.open_analysis(self._analysis_at(index.row())))
        self.analyses_table = table
        layout.addWidget(table, 1)
        row = QtWidgets.QHBoxLayout()
        button = QtWidgets.QPushButton("Open")
        button.setToolTip("Show its tables, and put its recipe into the forms")
        button.clicked.connect(
            lambda: self.open_analysis(self._analysis_at(self.analyses_table.currentIndex().row()))
        )
        row.addWidget(button)
        button = QtWidgets.QPushButton("Check again")
        button.clicked.connect(self.refresh_analyses)
        row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        self.analyses_message = QtWidgets.QLabel("")
        self.analyses_message.setWordWrap(True)
        layout.addWidget(self.analyses_message)
        return tab

    # ------------------------------------------------------------------
    # The project and the data

    def _choose_project(self) -> None:
        root = QtWidgets.QFileDialog.getExistingDirectory(self, "Open a behapy project")
        if root:
            self.open_project(root)

    def open_project(self, root) -> None:
        """Open a project folder: its derivatives and its analyses."""
        self.cancel()
        self.dataset = Dataset(root)
        self.project_label.setText(str(self.dataset.root))
        self.setWindowTitle(f"behapy: event extraction {self.dataset.root}")
        self.steps = []
        self.excluded_types = set()
        self.excluded_levels = {}
        self._show(None)
        self.refresh()
        logger.info(f"Opened the project {self.dataset.root} for event extraction.")
        self.projectOpened.emit(str(self.dataset.root))

    @property
    def root(self):
        return None if self.dataset is None else self.dataset.root

    def refresh(self) -> None:
        """Read the derivatives and the analyses of the project again."""
        if self.dataset is None:
            return
        current = self.derivative_box.currentText()
        names = self.dataset.derivatives()
        default = None
        try:
            default = self.dataset.default_derivative
        except ValueError:
            pass
        self.derivative_box.blockSignals(True)
        self.derivative_box.clear()
        self.derivative_box.addItems(names)
        for choice in (current, default):
            if choice in names:
                self.derivative_box.setCurrentText(choice)
                break
        self.derivative_box.blockSignals(False)
        self.choose_derivative()
        self.refresh_analyses()

    def choose_derivative(self, name: str | None = None) -> None:
        """Read a derivative: its recordings, signals and events."""
        if name is not None:
            self.derivative_box.setCurrentText(name)
            return
        self.derivative = None
        self._view_trace = self._view_events = None
        name = self.derivative_box.currentText()
        signal = self.signal_box.currentText()
        self.signal_box.blockSignals(True)
        self.signal_box.clear()
        if self.dataset is not None and name:
            try:
                self.derivative = self.dataset.derivative(name)
            except Exception as e:  # what does not load is shown, not raised
                self._data_error(f"The derivative {name!r} does not load: {e}")
        if self.derivative is not None:
            self.signal_box.addItems(self.derivative.signals)
            if signal in self.derivative.signals:
                self.signal_box.setCurrentText(signal)
            self.recordings_model.set_frame(self.derivative.recordings)
            self.recordings_table.resizeColumnsToContents()
            self._show_recordings()
        else:
            self.recordings_model.set_frame(None)
            self.recording_view.set_recordings([])
            if self.dataset is not None and not name:
                self._data_error("The project has no derivative of preprocessed recordings.")
        self.signal_box.blockSignals(False)
        self._fill_tree()
        self.check_data()
        self.update_events()

    def _data_changed(self) -> None:
        self.check_data()
        self.update_recording_view()

    def _recording_clicked(self, row: int) -> None:
        if row >= 0:
            self.recording_view.choose(RecordingId(*self.recordings_model.key(row)[:5]))

    def _data_error(self, text: str) -> None:
        self.data_message.setStyleSheet(error_style())
        self.data_message.setText(text)

    def mixed_methods(self) -> str:
        return "allow" if self.mixed.isChecked() else "raise"

    def check_data(self) -> bool:
        """Say whether the signal can be analysed as it is chosen: the
        error of ``Derivative.dff`` for recordings normalised with
        different methods, and of ``Derivative.fs`` for different
        sampling rates."""
        self._update_actions()
        if self.derivative is None:
            return False
        signal = self.signal_box.currentText()
        if not signal:
            self._data_error("The derivative has no signal.")
            return False
        # the recordings that the Events pane keeps
        derivative = self.kept_derivative()
        n_out = self._n_recordings(self.derivative) - self._n_recordings(derivative)
        out = f" ({n_out} left out under Events)" if n_out else ""
        if signal not in derivative.signals:
            self._data_error(f"No recording that is kept has the signal {signal!r}{out}.")
            return False
        rows = derivative.recordings.xs(signal, level="signal")
        problems = []
        methods = sorted(set(rows["method"]))
        if len(methods) > 1 and self.mixed_methods() == "raise":
            try:
                # it checks the methods before it reads any recording
                derivative.dff(signal, mixed_methods="raise")
            except ValueError as e:
                problems.append(
                    f"{e} Tick the box above to analyse them together."
                )
        try:
            fs = derivative.fs(signal)
        except ValueError as e:
            problems.append(str(e))
            fs = None
        if problems:
            self._data_error(" ".join(problems))
            return False
        self.data_message.setStyleSheet("")
        self.data_message.setText(
            f"{len(rows)} recordings of {signal!r} at {fs:g} Hz, normalised with "
            f"{', '.join(methods)}{out}."
        )
        return True

    @staticmethod
    def _n_recordings(derivative) -> int:
        return len(derivative.recordings.index.droplevel("signal").unique())

    def _show_recordings(self) -> None:
        """List the recordings kept under the trace."""
        derivative = self.kept_derivative()
        keys = [] if derivative is None else dict.fromkeys(key[:5] for key in derivative.recordings.index)
        self.recording_view.set_recordings([RecordingId(*key) for key in keys])

    # ------------------------------------------------------------------
    # The events recipe

    def events_recipe(self) -> EventsRecipe:
        """The steps, and the event types and the recordings left out that
        the derivative holds."""
        types, levels = self.excluded_types, self.excluded_levels
        if self.derivative is not None:
            types = types & set(self.raw_types())
            held = self._all_values()
            levels = {name: values & held.get(name, set()) for name, values in levels.items()}
        return EventsRecipe(
            self.steps, exclude_types=types,
            exclude_levels={name: sorted(values) for name, values in levels.items() if values},
        )

    def kept_derivative(self):
        """The derivative without the recordings left out, or None."""
        if self.derivative is None:
            return None
        return self.events_recipe().kept(self.derivative)

    def _recording_index(self) -> pd.MultiIndex:
        return self.derivative.recordings.index.droplevel("signal").unique()

    def _all_values(self) -> dict:
        index = self._recording_index()
        return {name: set(index.get_level_values(name)) for name in RecordingId.LEVELS}

    def level_values(self) -> dict:
        """The values of each name of the recordings of the derivative that
        has more than one, sorted: those that can be left out."""
        if self.derivative is None:
            return {}
        values = {name: sorted(v) for name, v in self._all_values().items()}
        return {name: v for name, v in values.items() if len(v) > 1}

    def raw_types(self) -> list:
        """The event types of the events files of the derivative, sorted."""
        if self.derivative is None:
            return []
        return sorted(set(self.derivative.events.index.get_level_values("event_id")))

    def _fill_tree(self) -> None:
        """List the event types and the names of the recordings, each value
        checked unless it is left out."""
        tree = self.include_tree
        tree.blockSignals(True)
        tree.clear()
        if self.derivative is not None:
            counts = self.derivative.events.index.get_level_values("event_id").value_counts()
            types = self.raw_types()
            group = self._add_group(
                "event_id", f"Event types ({len(types)})",
                [(name, f"{name}  ({_n(counts[name], 'event')})") for name in types],
                self.excluded_types,
            )
            group.setExpanded(True)
            index = self._recording_index()
            for name, values in self.level_values().items():
                n = index.get_level_values(name).value_counts()
                self._add_group(
                    name, f"{name} ({len(values)})",
                    [(value, f"{value}  ({_n(n[value], 'recording')})") for value in values],
                    self.excluded_levels.get(name, set()),
                )
        tree.blockSignals(False)

    def _add_group(self, key: str, text: str, values: list, excluded: set):
        group = QtWidgets.QTreeWidgetItem(self.include_tree, [text])
        group.setData(0, QtCore.Qt.ItemDataRole.UserRole, key)
        group.setFlags(group.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
        for value, label in values:
            item = QtWidgets.QTreeWidgetItem(group, [label])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, value)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                0, QtCore.Qt.CheckState.Unchecked if value in excluded else QtCore.Qt.CheckState.Checked
            )
        _group_state(group)
        return group

    def tree_group(self, key: str):
        """The item of the tree of the event types (``"event_id"``) or of a
        name of the recordings, or None."""
        for i in range(self.include_tree.topLevelItemCount()):
            item = self.include_tree.topLevelItem(i)
            if item.data(0, QtCore.Qt.ItemDataRole.UserRole) == key:
                return item
        return None

    def _include_changed(self, item: QtWidgets.QTreeWidgetItem) -> None:
        """A check box of the tree: a group checks or unchecks all of it."""
        self.include_tree.blockSignals(True)
        try:
            group = item.parent()
            if group is None:
                state = item.checkState(0)
                if state == QtCore.Qt.CheckState.PartiallyChecked:
                    state = QtCore.Qt.CheckState.Checked
                for i in range(item.childCount()):
                    item.child(i).setCheckState(0, state)
                group = item
            _group_state(group)
        finally:
            self.include_tree.blockSignals(False)
        key = group.data(0, QtCore.Qt.ItemDataRole.UserRole)
        held = {group.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole) for i in range(group.childCount())}
        out = {
            group.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole)
            for i in range(group.childCount())
            if group.child(i).checkState(0) != QtCore.Qt.CheckState.Checked
        }
        # a value of another derivative stays left out
        if key == "event_id":
            self.excluded_types = (self.excluded_types - held) | out
            self.update_events()
        else:
            self.excluded_levels[key] = (self.excluded_levels.get(key, set()) - held) | out
            self._recordings_changed()

    def _recordings_changed(self) -> None:
        self._show_recordings()
        self.check_data()
        self.update_events()

    def set_excluded_types(self, types) -> None:
        """Leave out the events of these types of the events files, and
        keep those of the others."""
        self.excluded_types = set(types)
        self._fill_tree()
        self.update_events()

    def set_excluded_levels(self, levels: dict) -> None:
        """Leave out the recordings that have these values of their names
        (a dict of a name to one value or several), with their events and
        their data, and keep the others."""
        self.excluded_levels = {
            name: {values} if isinstance(values, str) else set(values)
            for name, values in levels.items()
        }
        self._fill_tree()
        self._recordings_changed()

    def _types_before(self, index: int) -> list:
        if self.derivative is None:
            return []
        try:
            recipe = replace(self.events_recipe(), steps=tuple(self.steps[:index]))
            events = recipe.run(self.derivative)
        except Exception:
            return []
        return sorted(set(events.index.get_level_values("event_id")))

    def update_events(self) -> None:
        """Show the steps, and the events per recording and type after them."""
        current = self.step_list.currentRow()
        self.step_list.clear()
        for step in self.steps:
            self.step_list.addItem(describe_step(step))
        if 0 <= current < len(self.steps):
            self.step_list.setCurrentRow(current)
        self._events_now = None
        if self.derivative is None:
            self.counts_model.set_frame(None)
            self.events_message.setText("")
            self.template_form.set_types([])
            self.update_stale()
            self.update_recording_view()
            return
        recipe = self.events_recipe()
        excluded = recipe.exclude_types
        events = replace(recipe, steps=()).apply(self.derivative.events)
        for n, step in enumerate(self.steps, start=1):
            try:
                events = step.apply(events)
            except Exception as e:  # the message of find_events is shown
                self.events_message.setStyleSheet(error_style())
                self.events_message.setText(
                    f"Step {n} fails: {type(e).__name__}: {e} The counts are those "
                    f"before it."
                )
                break
        else:
            self._events_now = events
            # the types that the templates can fit; unchanged when a step fails
            self.template_form.set_types(sorted(set(events.index.get_level_values("event_id"))))
            self.events_message.setStyleSheet("")
            left_out = f" ({', '.join(excluded)} left out)" if excluded else ""
            n_out = self._n_recordings(self.derivative) - self._n_recordings(recipe.kept(self.derivative))
            recordings = f" {_n(n_out, 'recording')} left out." if n_out else ""
            self.events_message.setText(
                f"{len(events)} events of {events.index.get_level_values('event_id').nunique()} "
                f"types{left_out}.{recordings}"
            )
        self.counts_model.set_frame(event_counts(events))
        self.counts_table.resizeColumnsToContents()
        self.update_stale()
        self.update_recording_view()

    def add_step(self, step, index: int | None = None) -> None:
        self.steps.insert(len(self.steps) if index is None else index, step)
        self.update_events()

    def replace_step(self, index: int, step) -> None:
        self.steps[index] = step
        self.update_events()

    def remove_step(self, index: int) -> None:
        if 0 <= index < len(self.steps):
            del self.steps[index]
            self.update_events()

    def move_step(self, index: int, by: int) -> None:
        to = index + by
        if 0 <= index < len(self.steps) and 0 <= to < len(self.steps):
            self.steps.insert(to, self.steps.pop(index))
            self.update_events()
            self.step_list.setCurrentRow(to)

    def edit_step(self, *, kind: str | None = None) -> None:
        """A dialog for a new step of ``kind``, or for the selected step."""
        index = self.step_list.currentRow()
        if kind is None:
            if not 0 <= index < len(self.steps):
                return
            step = self.steps[index]
            kind = type(step).__name__
            before = index
        else:
            step = None
            before = len(self.steps)
        dialog = StepDialog(kind, step, self._types_before(before), self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            if step is None:
                self.add_step(dialog.step)
            else:
                self.replace_step(index, dialog.step)

    # ------------------------------------------------------------------
    # Runs

    def recipe(self, kind: str):
        """The recipe of ``kind`` (``"erts"`` or ``"templates"``) as the
        forms have it.

        Raises:
            ValueError, TypeError: What the forms or the recipe refuse.
        """
        form = self.ert_form if kind == "erts" else self.template_form
        signal = self.signal_box.currentText()
        if not signal:
            raise ValueError("Choose a derivative and a signal under Data.")
        return _KINDS[kind](
            signal,
            **form.values(),
            quantity=self.quantity_box.currentText(),
            mixed_methods=self.mixed_methods(),
            events=self.events_recipe(),
        )

    def _message(self, text: str, error: bool = False) -> None:
        self.state.setStyleSheet(error_style() if error else "")
        self.state.setText(text)

    def run(self, kind: str) -> bool:
        """Run the recipe of ``kind`` on the derivative in a worker."""
        if self.derivative is None or (self.job is not None and not self.job[0].finished):
            return False
        try:
            recipe = self.recipe(kind)
        except (ValueError, TypeError) as e:
            self._message(str(e), error=True)
            return False
        if not self.check_data():
            self._message(self.data_message.text(), error=True)
            return False
        derivative = self.derivative
        job = self.pool.submit(recipe.run, derivative, progress=PROGRESS)
        job.label = f"{recipe.title} in {derivative.name}"
        self.job = (job, recipe, derivative)
        self._pace = None
        self.progress.setRange(0, 0)
        self._message(f"{recipe.title}: starting in a worker process…")
        self._update_actions()
        return True

    def _time_left(self, done: int, total: int, item) -> str:
        """", about 5 min left": the time the rest of the count takes at
        its pace so far; "" for the first 10 s of a count. A count starts
        again when its total or the kind of its items changes."""
        now = time.monotonic()
        count = (total, isinstance(item, str))
        if self._pace is None or self._pace[0] != count or done < self._pace[2]:
            self._pace = (count, now, done)
            return ""
        _, start, first = self._pace
        elapsed = now - start
        if elapsed < 10 or done <= first:
            return ""
        return f", about {_duration(elapsed / (done - first) * (total - done))} left"

    def cancel(self) -> None:
        """Stop the run, if any."""
        if self.job is not None and not self.job[0].finished:
            self.pool.cancel(self.job[0])
            self._message("The run was cancelled.", error=True)
        self.job = None
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._update_actions()

    def _job_changed(self, job, recipe, derivative) -> None:
        if job.progress:
            done, total, item = job.progress
            self.progress.setRange(0, max(total, 1))
            self.progress.setValue(done)
            left = self._time_left(done, total, item)
            if isinstance(item, str):
                # a stage after the recordings, such as the penalty search
                # of a shrinkage fit, which may end before its total
                left = left.replace("about", "up to about")
                self._message(f"{recipe.title}: {item}, {done} of at most {total}{left}")
            else:
                self._message(f"{recipe.title}: {done} of {total}, {item}{left}")
        if not job.finished:
            return
        self.job = None
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if job.state is JobState.DONE else 0)
        if job.state is JobState.FAILED:
            self._message(f"{recipe.title} failed: {job.error}", error=True)
        elif job.state is JobState.DONE:
            self._message(f"{recipe.title}: done.")
            self._show({
                "recipe": recipe,
                "tables": recipe.tables(job.result),
                "result": job.result,
                "derivative": derivative,
                "analysis": None,
                "fs": recipe.events.kept(derivative).fs(recipe.signal),
                "info": _fit_info(job.result.fit) if isinstance(recipe, TemplateRecipe) else None,
            })
        self._update_actions()

    def _show(self, shown: dict | None) -> None:
        """Show a result in the views, or nothing."""
        self.shown = shown
        self.save_state.setText("")
        if shown is None:
            self.ert_view.clear()
            self.template_view.clear()
            self._drawn = {}
            self.update_stale()
            self.script.setPlainText("")
            self.shown_label.setText("Nothing is shown yet.")
            self._update_actions()
            self.update_recording_view()
            return
        recipe = shown["recipe"]
        tables = shown["tables"]
        if isinstance(recipe, ErtRecipe) or (recipe is None and "erts" in tables):
            kind = "erts"
        elif isinstance(recipe, TemplateRecipe) or "templates" in tables:
            kind = "templates"
        else:
            kind = None
        # a result is judged against the forms when its recipe and its
        # derivative are known
        if kind is not None:
            self._drawn.pop(kind, None)
            if recipe is not None and shown["derivative"] is not None:
                self._drawn[kind] = (recipe, shown["derivative"].name)
        self.update_stale()
        if kind == "erts":
            fs = shown.get("fs") or _fs_of(tables["erts"])
            if fs is not None:
                self.ert_view.set_erts(tables["erts"], fs)
            self.results.setCurrentWidget(self.ert_tab)
        elif kind == "templates":
            # the colours of the event types are those of the trace below
            order = None
            if recipe is not None and self.derivative is not None:
                events = self._events_of(recipe.events)
                if events is not None:
                    order = sorted(set(events.index.get_level_values("event_id")))
            self.template_view.set_tables(tables, shown.get("info"), order=order)
            self.results.setCurrentWidget(self.template_tab)
        script = shown.get("script")
        if script is None and recipe is not None and shown["derivative"] is not None:
            script = recipe.to_script(shown["derivative"])
        self.script.setPlainText(script or "")
        if shown["analysis"] is None:
            self.shown_label.setText(
                f"{recipe.title}, run on {shown['derivative'].name}; not saved."
            )
            # a name is suggested, unless one was typed
            suggestion = f"{'erts' if isinstance(recipe, ErtRecipe) else 'templates'}-{recipe.signal}"
            if self.name.text() in ("", self._suggested):
                self.name.setText(suggestion)
            self._suggested = suggestion
        else:
            title = recipe.title if recipe is not None else "Tables"
            self.shown_label.setText(f"{title}: the saved analysis {shown['analysis']!r}.")
        self._update_actions()
        self.update_recording_view()

    def stale_changes(self, kind: str) -> list:
        """What changed since the result drawn in the view of ``kind``
        (``"erts"`` or ``"templates"``) ran: some of ``"data"`` (the
        derivative, the signal, the quantity or the mixing of methods),
        ``"events"`` (the steps, or the types or the recordings left out)
        and ``"form"`` (its run form, or a field of it that does not
        read); [] when nothing did, or when the view shows no result with
        a recipe."""
        drawn = self._drawn.get(kind)
        if drawn is None:
            return []
        recipe, source = drawn
        changes = []
        data = (self.signal_box.currentText(), self.quantity_box.currentText(), self.mixed_methods())
        if (
            self.derivative is None or self.derivative.name != source
            or data != (recipe.signal, recipe.quantity, recipe.mixed_methods)
        ):
            changes.append("data")
        if self.derivative is not None and self.events_recipe() != recipe.events:
            changes.append("events")
        form = self.ert_form if kind == "erts" else self.template_form
        try:
            now = replace(recipe, **form.values())
        except (ValueError, TypeError):
            now = None
        if now != recipe:
            changes.append("form")
        return changes

    def update_stale(self) -> None:
        """Grey out a view whose result ran with other data, events or
        run form than those chosen now, and say which changed."""
        for kind, view in (("erts", self.ert_view), ("templates", self.template_view)):
            changes = self.stale_changes(kind)
            text = None
            if changes:
                what = " and the ".join(_STALE_WHAT[c] for c in changes)
                run = _RUN_NAMES[kind]
                text = (
                    f"Out of date: the {what} changed since these {run} ran. "
                    f"Run the {run} again to update them."
                )
            view.set_stale(text)

    # ------------------------------------------------------------------
    # The trace of a recording

    def _view_source(self):
        """The signal and quantity of the trace, the recipe whose events
        are drawn (None: the steps of the Events tab) and its tables: those
        of the result shown, when it was run on the chosen derivative."""
        shown = self.shown
        if (
            shown is not None and hasattr(shown["recipe"], "signal")
            and shown["derivative"] is not None and self.derivative is not None
            and shown["derivative"].name == self.derivative.name
        ):
            recipe = shown["recipe"]
            return recipe.signal, recipe.quantity, recipe, shown["tables"]
        return self.signal_box.currentText(), self.quantity_box.currentText(), None, {}

    def _trace_of(self, key) -> tuple:
        """The trace of ``(derivative, recording, signal, quantity)`` and
        its sampling rate; the trace is None when the recording has no such
        signal."""
        if self._view_trace is not None and self._view_trace[0] == key:
            return self._view_trace[1:]
        name, rec, signal, quantity = key
        pre = self.derivative.dataset.load_preprocessed(rec, name)
        trace = None
        if signal in set(pre.data.columns.get_level_values(0)):
            trace = pre.z(signal) if quantity == "z" else pre[signal]["dff"]
        self._view_trace = (key, trace, pre.fs)
        return trace, pre.fs

    def _events_of(self, recipe: EventsRecipe):
        """The events of the derivative after a recipe; None when it fails."""
        cached = self._view_events
        if cached is not None and cached[0] is self.derivative and cached[1] == recipe:
            return cached[2]
        try:
            events = recipe.run(self.derivative)
        except Exception:
            events = None
        self._view_events = (self.derivative, recipe, events)
        return events

    def update_recording_view(self) -> None:
        """Draw the trace of the chosen recording under the views, with
        its events (of the result shown, or after the steps of the Events
        tab) and the fit of the templates shown."""
        view = self.recording_view
        rec = view.current()
        signal, quantity, recipe, tables = self._view_source()
        view.set_fit_available("templates" in tables, "scales" in tables)
        if self.derivative is None or rec is None or not signal:
            view.draw(None, None, info="No recording is drawn.")
            return
        key = (self.derivative.name, rec, signal, quantity)
        try:
            trace, fs = self._trace_of(key)
        except Exception as e:  # a file that does not load is shown, not raised
            view.draw(None, None, info=f"The trace of {rec.stem} does not load: {e}")
            return
        if trace is None:
            view.draw(None, None, info=f"{rec.stem} has no signal {signal!r}.")
            return
        notes = []
        if recipe is not None:
            events = self._events_of(recipe.events)
            if events is None:
                notes.append("The events of the result shown cannot be made again.")
        else:
            events = self._events_now
            if events is None:
                notes.append("A step of the events fails: no events are drawn.")
        types, own = [], None
        if events is not None:
            types = sorted(set(events.index.get_level_values("event_id")))
            levels = list(RecordingId.LEVELS)
            try:
                own = events.xs(astuple(rec), level=levels)
            except KeyError:
                own = events.iloc[:0].droplevel(levels)
        fit, fit_label = None, ""
        if view.show_fit.isEnabled() and view.show_fit.isChecked() and events is not None:
            scales = None
            if view.scaled.isEnabled() and view.scaled.isChecked():
                scales = tables["scales"]
                try:
                    rows = scales.xs(astuple(rec), level=list(RecordingId.LEVELS))
                    skipped = int((rows["status"] != "ok").sum())
                except KeyError:
                    skipped = 0
                if skipped:
                    notes.append(f"{skipped} events without a scale are left out of the fit.")
            fit = template_fit(trace, rec, events, tables["templates"], fs=fs,
                               intercepts=tables.get("intercepts"), scales=scales)
            fit_label = "fit, scaled per event" if scales is not None else "fit of the templates"
        n = 0 if own is None else len(own)
        source = "of the result shown" if recipe is not None else "after the steps"
        info = f"{rec.stem}: {quantity} of {signal!r}; {n} events {source}."
        view.draw(key, trace, own, label=f"{signal} {quantity}", types=types,
                  windows=_windows(recipe, types), fit=fit, fit_label=fit_label,
                  info=" ".join([info, *notes]))

    # ------------------------------------------------------------------
    # Saving, export and the saved analyses

    def _save_message(self, text: str, error: bool = False) -> None:
        self.save_state.setStyleSheet(error_style() if error else "")
        self.save_state.setText(text)

    def save_analysis(self, name: str | None = None) -> bool:
        """Save the result of the last run as an analysis of the project."""
        shown = self.shown
        if shown is None or shown["result"] is None:
            self._save_message("Run the traces or the templates first.", error=True)
            return False
        name = (name if name is not None else self.name.text()).strip()
        if not name:
            self._save_message("Name the analysis.", error=True)
            return False
        try:
            folder = shown["recipe"].save_analysis(
                shown["derivative"], shown["result"], name, overwrite=self.overwrite.isChecked()
            )
        except FileExistsError:
            self._save_message(
                f"The analysis {name!r} exists: tick 'Replace' to replace it.", error=True
            )
            return False
        except (ValueError, FileNotFoundError) as e:
            self._save_message(str(e), error=True)
            return False
        logger.info(f"Saved the analysis {name} in {folder}.")
        shown["analysis"] = name
        self._show(shown)
        self.refresh_analyses()
        self._save_message(f"Saved as {folder}.")
        return True

    def export(self, folder=None) -> list:
        """Write the tables shown, their recipe and a script that writes
        them into ``folder``; None asks for the folder."""
        shown = self.shown
        if shown is None:
            return []
        if folder is None:
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Export into a folder")
            if not folder:
                return []
        recipe = shown["recipe"]
        script = None
        if recipe is not None and shown["derivative"] is not None:
            try:
                script = recipe.to_script(shown["derivative"], folder)
            except ValueError as e:
                self._save_message(f"No script is exported: {e}", error=True)
        written = _export.export(
            folder,
            shown["tables"],
            recipe=None if recipe is None else recipe_to_dict(recipe),
            script=script,
            fmt=self.format.currentText(),
        )
        self._save_message(f"Exported {len(written)} files into {folder}.")
        return written

    def _analysis_at(self, row: int):
        frame = self.analyses_model.frame()
        if row < 0 or row >= len(frame):
            return None
        return frame.iloc[row]["analysis"]

    def refresh_analyses(self, *, wait: bool = False) -> None:
        """List the saved analyses, each with whether it is stale.

        Whether an analysis is stale is found by reading every file of
        the recordings it read, so the list is made in a thread and
        shown when it is ready; ``wait`` makes it here and now.
        """
        if self.dataset is None:
            self._show_analyses(_analysis_rows(None))
            return
        if wait:
            # a list made earlier is shown first, not after this one
            self.wait_for_analyses()
            self._show_analyses(_analysis_rows(self.dataset))
            return
        if self._listing is not None and not self._listing.done():
            self._list_again = True
            return
        self._list_again = False
        self.analyses_message.setText("Checking the saved analyses…")
        self._listing = self._threads.submit(_analysis_rows, self.dataset)

    def _show_analyses(self, frame: pd.DataFrame) -> None:
        self.analyses_model.set_frame(frame)
        self.analyses_table.resizeColumnsToContents()
        self.analyses_message.setText(f"{len(frame)} analyses." if len(frame) else "No analysis is saved.")

    def wait_for_analyses(self, timeout: float = 60.0) -> None:
        """Wait until the list of the saved analyses is shown (for scripts
        and tests)."""
        while self._listing is not None:
            self._listing.result(timeout)
            self.poll()

    def open_analysis(self, name) -> bool:
        """Show a saved analysis, and put its recipe into the forms."""
        if self.dataset is None or name is None:
            return False
        try:
            analysis = self.dataset.load_analysis(name)
        except (FileNotFoundError, ValueError) as e:
            self.analyses_message.setText(str(e))
            return False
        recipe = None
        if analysis.recipe is not None:
            try:
                recipe = recipe_from_dict(analysis.recipe)
            except ValueError as e:
                self.analyses_message.setText(f"Its recipe does not read: {e}")
        derivative = None
        if analysis.source in self.dataset.derivatives():
            self.choose_derivative(analysis.source)
            derivative = self.derivative
        if isinstance(recipe, (ErtRecipe, TemplateRecipe)):
            self.signal_box.setCurrentText(recipe.signal)
            self.quantity_box.setCurrentText(recipe.quantity)
            self.mixed.setChecked(recipe.mixed_methods == "allow")
            self.steps = list(recipe.events.steps)
            self.excluded_types = set(recipe.events.exclude_types)
            self.set_excluded_levels(recipe.events.levels())
            form = self.ert_form if isinstance(recipe, ErtRecipe) else self.template_form
            form.set_recipe(recipe)
        fs = None
        if derivative is not None and recipe is not None and hasattr(recipe, "signal"):
            try:
                fs = recipe.events.kept(derivative).fs(recipe.signal)
            except (KeyError, ValueError):
                fs = None
        self._show({
            "recipe": recipe,
            "tables": analysis.tables,
            "result": None,
            "derivative": derivative,
            "analysis": name,
            "fs": fs,
            "info": {"saved with behapy": analysis.behapy_version, "source": analysis.source},
            "script": analysis.script,
        })
        self.name.setText(name)
        return True

    # ------------------------------------------------------------------
    # The workers

    def _update_actions(self) -> None:
        running = self.job is not None and not self.job[0].finished
        ready = self.derivative is not None
        for kind in _KINDS:
            button = getattr(self, f"run_{kind}_button", None)
            if button is not None:
                button.setEnabled(ready and not running)
        self.cancel_button.setEnabled(running)
        shown = getattr(self, "shown", None)
        self.save_button.setEnabled(shown is not None and shown["result"] is not None)
        self.export_button.setEnabled(shown is not None)

    def poll(self) -> list:
        """Read what the worker sent: progress, log records and results;
        and show the list of the saved analyses once it is made."""
        if self._listing is not None and self._listing.done():
            listing, self._listing = self._listing, None
            try:
                self._show_analyses(listing.result())
            except Exception as e:  # the folder went away, for one
                self.analyses_message.setText(f"The analyses cannot be listed: {e}")
            if self._list_again:
                self.refresh_analyses()
        changed = self.pool.poll(0)
        for job in changed:
            seen = self._log_seen.get(job.id, 0)
            for entry in job.logs[seen:]:
                self.log.add(entry.level, entry.logger, entry.message, entry.created, job.label)
            self._log_seen[job.id] = len(job.logs)
            if self.job is not None and job is self.job[0]:
                self._job_changed(*self.job)
        return changed

    def wait_for(self, job, timeout: float = 120.0) -> None:
        """Poll until ``job`` has finished (for scripts and tests)."""
        deadline = QtCore.QDeadlineTimer(int(timeout * 1000))
        while not job.finished:
            if deadline.hasExpired():
                raise TimeoutError(f"{job.label} has not finished.")
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
            self.poll()
        self.poll()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        logging.getLogger("behapy").removeHandler(self.log_handler)
        if self._own_pool:
            self.pool.close()
        self._threads.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

