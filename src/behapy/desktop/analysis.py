"""The event extraction window.

It runs the recipes of ``behapy.workbench`` on a derivative of the
project: the data (a derivative, a signal, ``dff`` or ``z``, and whether
recordings normalised with different methods may be analysed together),
the events recipe (its steps, with the events of each type per
recording after them; the types of the events files are opt-in, each
unchecked until checked, unless the recipe of a saved analysis was
opened), the event-related transients (ERTs,
``extract_erts``) and the templates with the scales of the events
(``two_level_fit``). The ERTs and the templates have one set of windows
of the event types (``TypeWindows``), edited in the form of the ERTs or
dragged on the panels of their view, and each run its own checks of the
types it takes: those of the ERTs are opt-in, unchecked until checked,
and a panel is drawn per type checked. The traces are cut wider than
their windows, to be seen past them, and are saved and exported cut to
their windows. Under the views, the trace of a recording is drawn with
its events and the fit of the templates shown, or the windows being
set. A run takes place in a
worker process (``JobPool``), with progress and cancel.

The tab of the ERTs and the tab of the templates each hold their own
result (``tab_results``): the last run of their kind, or a saved
analysis of that kind opened, which goes to the tab of its kind. A
result is shown in its views, greyed out once the data, the events or
its run form are not those it ran with. The bar on top of each of the
two tabs (``saving.ResultBar``) says what the tab holds and whether it
is saved, saved as which analysis, a saved analysis opened or out of
date, and holds Save and Export. Save, or Ctrl+S on the tab, opens the
Save dialog (``saving.SaveDialog``): the name, the folder, what goes in
it and a warning when the name is taken, which the save replaces. It
saves the result of that tab, as it ran, as an analysis of the project
(``derivatives/<name>/``, through ``Dataset.save_analysis``). Export
writes it into a folder with its recipe and the script that makes it
again. ``save_analysis`` and ``export`` do the same without a dialog.
The Script tab shows the script of the tab of results viewed last, and
the trace of a recording its events. The saved analyses are listed,
each marked when the recordings it read have changed since, and one can
be opened again.
"""

from __future__ import annotations

import datetime
import logging
import time
from concurrent import futures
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
    FindEvents,
    JobPool,
    JobState,
    KeepEvents,
    LeaveOutEvents,
    TemplateRecipe,
    pooling_columns,
    recipe_from_dict,
    recipe_to_dict,
)
from behapy.workbench.event_steps import (
    find_preview,
    group_picks,
    map_picks,
    rejected_intervals,
    step_trail,
    type_origins,
)
from behapy.workbench.recipes import QUANTITIES, fixed_durations
from behapy.workbench.summaries import event_counts, template_fit

from . import export as _export
from .events_tab import EventsTab, RecordingsGrid, keep_summary
from .recipe_forms import CHECK_TYPES, NO_TYPES, USE_TYPES, ErtForm, TemplateForm, TypeWindows, names_text
from .saving import ExportDialog, ResultBar, SaveDialog, escape, result_counts, table_notes, when_text
from .theme import error_style, theme
from .views import ErtView, RecordingView, TemplateView, type_color
from .widgets import FrameModel, LogPane, QtLogHandler

__all__ = ["AnalysisWindow"]

logger = logging.getLogger(__name__)

_KINDS = {"erts": ErtRecipe, "templates": TemplateRecipe}
_LEVELS = list(RecordingId.LEVELS)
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
_STALE_WHAT = {
    "data": "data", "events": "events", "form": "run form", "columns": "columns of the recordings",
}
# the views and the runs of the kinds of results
_RUN_NAMES = {"erts": "ERTs", "templates": "templates"}
# the buttons of the runs
_RUN_TEXTS = {"erts": "Run the ERTs", "templates": "Run the templates"}
# the results in the titles of the dialogs
_LONG_NAMES = {"erts": "event-related transients", "templates": "templates"}
# what the bar of a tab of results says before it holds a result
_EMPTY_HINTS = {
    "erts": "No ERTs yet: check the types and set their windows, then <b>Run the ERTs</b>.",
    "templates": "No templates yet: check the types to fit and set the form, then "
                 "<b>Run the templates</b>.",
}
# the results of the recipes of saved analyses, by the type of the recipe
_RECIPE_RESULTS = {"ErtRecipe": "ERTs", "TemplateRecipe": "templates", "EventsRecipe": "events"}


def _kind_of(recipe, tables: dict) -> str | None:
    """The kind of a result, "erts" or "templates", from its recipe, or
    from its tables without one; None for neither."""
    if isinstance(recipe, ErtRecipe) or (recipe is None and "erts" in tables):
        return "erts"
    if isinstance(recipe, TemplateRecipe) or (recipe is None and "templates" in tables):
        return "templates"
    return None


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


def _minutes(text: str) -> float | None:
    """Minutes typed, in seconds; None when empty."""
    text = text.strip()
    if not text:
        return None
    try:
        return float(text) * 60.0
    except ValueError:
        raise ValueError(f"A time is a number of minutes, not {text!r}.") from None


def _warning() -> str:
    from .theme import colors

    return colors().warning


def _preview(step, before: pd.DataFrame, data=None, fs=None) -> dict:
    """What a step does to its events: the events after it, or why it
    fails; for a find step, what it finds (``find_preview``), and for a
    keep step what it keeps, with the traces ``data`` (``keep_summary``)."""
    try:
        after = step.apply(before)
    except Exception as e:  # what a step refuses is shown with its form
        return {"error": f"{type(e).__name__}: {e}", "after": None}
    out = {"error": "", "after": after}
    if isinstance(step, FindEvents):
        out["find"] = find_preview(before, after, step)
    elif isinstance(step, KeepEvents):
        out["keep"] = keep_summary(before, step, data, fs)
    return out


def _read_traces(dataset, name: str, keys, signal: str, quantity: str) -> tuple:
    """The trace of each recording, from time 0, and the sampling rate."""
    data, fs = {}, None
    for key in keys:
        pre = dataset.load_preprocessed(RecordingId(*key), name)
        if signal not in set(pre.data.columns.get_level_values(0)):
            continue
        trace = pre.z(signal) if quantity == "z" else pre[signal]["dff"]
        values = trace.to_numpy(dtype=float)
        start = trace.index[0] if len(trace) else 0.0
        start = start.total_seconds() if hasattr(start, "total_seconds") else float(start)
        pad = int(round(start * pre.fs))
        if pad > 0:
            values = np.concatenate([np.full(pad, np.nan), values])
        data[tuple(key)] = values
        fs = pre.fs
    return data, fs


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
        # the types of the events files are opt-in: with no steps, in a
        # project opened or another derivative, none is checked (each is
        # in excluded_types), and a type read later that is not among
        # those seen comes unchecked; once the events recipe of a saved
        # analysis is put in, a type it does not leave out is kept, as
        # its script keeps it
        self._types_opt_in = True
        self._types_seen: set = set()
        # recordings left out one by one (tuples of their names), stretches
        # of time left out (recording or None, start, end, reason) and the
        # time analysed of each recording ((start, end) in s, or None)
        self.excluded_recordings: set = set()
        self.stretches: list = []
        self.time_range = None
        # the events step by step, where each type comes from, the rejected
        # data of the derivative and the colours of the types
        self._trail = None
        self._origins: dict = {}
        self._rejected = None
        self._colors: dict = {}
        # the step edited in the Events tab: (kind, index of the step or
        # None for a new one, index it goes to), and its preview, made in
        # a thread: (number, future)
        self._editing = None
        self._preview_threads = ThreadPoolExecutor(1, thread_name_prefix="behapy-preview")
        self._preview_job = None
        self._preview_n = 0
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self.preview_step)
        # the traces of the recordings for a preview, read in a thread, by
        # (derivative, signal, quantity): a future of a dict
        self._data_jobs: dict = {}
        self._data_threads = ThreadPoolExecutor(1, thread_name_prefix="behapy-traces")
        self._waiting_data = False
        # the steps run in a thread when the events are many: (number,
        # derivative, recipe, future) of the run that is on its way
        self._trail_threads = ThreadPoolExecutor(1, thread_name_prefix="behapy-events")
        self._trail_job = None
        self._trail_n = 0
        # the raster zooms to the whole sessions once the events of a
        # derivative read are first drawn, when the steps run in a thread
        self._zoom_pending = False
        # what the derivative was read from (Dataset.derivative_state), so
        # that the tab shown again reads it again only when that changed
        self._read_print = None
        # the columns of the recordings of the project (etc/columns.json)
        self.columns: list = []
        # the types of the events files and their events
        self._raw_counts: dict = {}
        self._own_pool = pool is None
        self.pool = JobPool(1) if pool is None else pool
        self.job = None
        # (the count, its start, done at its start) of the pace of a run
        self._pace = None
        # the result of each tab of results, by kind ("erts",
        # "templates"): the last run of that kind, or a saved analysis of
        # that kind opened; None while the tab has none. A result is a
        # dict: its recipe, tables, the result of the run (None for a
        # saved analysis), the traces cut wide (of the ERTs), the
        # derivative and the name of its source, the name it is saved as
        # (None while it is not), when it ran or was saved, its sampling
        # rate, what the fit holds besides its tables, and its script
        self.tab_results: dict = dict.fromkeys(_KINDS)
        # the tab of results viewed last: the Script tab shows its script,
        # and the trace of a recording its events
        self._last_kind = "erts"
        # the name saved or opened last of each kind, which the Save
        # dialog suggests; the format and the folder of the last export
        self._saved_names: dict = {}
        self._export_format = _export.FORMATS[0]
        self._export_folder = ""
        # the dialogs open, of a save and of an export
        self.save_dialog = None
        self.export_dialog = None
        # a saved analysis to select in their list once it is listed
        self._select_pending = None
        self._log_seen: dict = {}
        # the list of the saved analyses is made in a thread
        self._threads = ThreadPoolExecutor(1, thread_name_prefix="behapy-analyses")
        self._listing = None
        self._list_again = False
        # the recipe of the result drawn in a view, and the name of the
        # derivative it ran on, by kind ("erts", "templates")
        self._drawn: dict = {}
        # the events after the steps (None when a step fails), and what
        # the view of a recording read last: (key, trace, fs), and the
        # events of the last recipes of results, [(derivative, events
        # recipe, events)], one for each tab of results
        self._events_now = None
        self._view_trace = None
        self._view_events: list = []
        # the recipe and the types of the trace of a recording drawn
        self._view_windows = (None, [])
        # whether the trace of a recording shows the windows being set
        self._spans_shown = False
        # the project and the derivative whose types the ERTs check: another
        # starts with none checked
        self._checks_source = None
        # what the Events tab shows of the types that the runs take: the
        # types taken, and the events they were shown with
        self._taken_shown = None
        self._taken_of = None
        self._build()
        # a view is greyed out once what its result ran with changes
        self.ert_form.changed.connect(self.update_stale)
        self.template_form.changed.connect(self.update_stale)
        self.ert_form.changed.connect(lambda: self._feed_panels(forms=True))
        self.template_form.changed.connect(lambda: self._feed_panels(forms=True))
        self._feed_panels(fs=True, events=True, forms=True)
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
        # always a read, unlike the tab shown again
        self.read_again_action = toolbar.addAction("Read the project again", lambda: self.refresh(force=True))

        # the left side: the data and the saved analyses, one pane above
        # the other
        self.panes = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.panes.setChildrenCollapsible(False)
        for pane, title in (
            (self._data_tab(), "Data"),
            (self._saved_tab(), "Saved analyses"),
        ):
            box = QtWidgets.QGroupBox(title)
            box_layout = QtWidgets.QVBoxLayout(box)
            box_layout.setContentsMargins(4, 4, 4, 4)
            box_layout.addWidget(pane)
            self.panes.addWidget(box)
        self.panes.setSizes([640, 260])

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
        # the Script tab: the script of the tab of results viewed last
        self.script = QtWidgets.QPlainTextEdit()
        self.script.setReadOnly(True)
        self.script.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.script_label = QtWidgets.QLabel()
        self.script_label.setWordWrap(True)
        self.script_tab = QtWidgets.QWidget()
        script_layout = QtWidgets.QVBoxLayout(self.script_tab)
        script_layout.setContentsMargins(0, 4, 0, 0)
        script_layout.addWidget(self.script_label)
        script_layout.addWidget(self.script, 1)
        # the bar on top of each tab of results: what it holds, whether it
        # is saved, and Save and Export
        self.bars: dict = {}
        # one set of windows of the event types, for the traces and the
        # templates; the panels of the view of the traces set them too
        self.windows = TypeWindows(parent=self)
        self.ert_form = ErtForm(self.windows)
        self.template_form = TemplateForm(self.windows)
        self.ert_view.set_checks(self.ert_form.checks)
        self.ert_view.recording_changed.connect(self._windows_on_recording_changed)
        self.template_form.event_types.traces_requested.connect(self.show_windows)
        self.run_forms: list = []
        self.ert_tab = self._result_tab(self.ert_view, self.ert_form, "erts", _RUN_TEXTS["erts"])
        self.template_tab = self._result_tab(
            self.template_view, self.template_form, "templates", _RUN_TEXTS["templates"]
        )
        # the run of the ERTs says when no type is checked to cut, and the
        # Events tab which types the runs take
        self.ert_form.checks.changed.connect(self._update_actions)
        for form in (self.ert_form, self.template_form):
            form.checks.changed.connect(lambda: self._show_taken())
        self.events_tab = EventsTab(self)
        self.step_list = self.events_tab.step_list
        self.events_message = self.events_tab.events_message
        self.counts_model = self.events_tab.counts_model
        self.counts_table = self.events_tab.counts_table
        self.results = QtWidgets.QTabWidget()
        self.results.addTab(self.events_tab, "Events")
        self.results.addTab(self.ert_tab, "Event-related transients")
        self.results.addTab(self.template_tab, "Templates")
        self.results.addTab(self.script_tab, "Script")
        self.results.currentChanged.connect(self._tab_changed)
        # the forms of the runs fold away, to give the views the width
        self.fold_button = QtWidgets.QToolButton()
        self.fold_button.setCheckable(True)
        self.fold_button.setText("Hide the run forms")
        self.fold_button.toggled.connect(self.fold_forms)
        self.results.setCornerWidget(self.fold_button, QtCore.Qt.Corner.TopRightCorner)
        # Ctrl+S saves the result of the tab of results on screen
        self.save_action = QtGui.QAction("Save to the project…", self)
        self.save_action.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        self.save_action.triggered.connect(lambda: self.save_shortcut())
        self.addAction(self.save_action)

        right = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(right)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.progress, 1)
        row.addWidget(self.cancel_button)
        layout.addLayout(row)
        layout.addWidget(self.state)
        self.recording_view = RecordingView()
        self.recording_view.changed.connect(self._recording_changed)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(self.results)
        split.addWidget(self.recording_view)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([680, 240])
        layout.addWidget(split, 1)

        main = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        main.addWidget(self.panes)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        main.setSizes([360, 1140])
        self.setCentralWidget(main)

        self.log = LogPane()
        dock = QtWidgets.QDockWidget("Log", self)
        dock.setObjectName("analysis log")
        dock.setWidget(self.log)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        # a few lines of the log, so that the panes and the views have the height
        self.resizeDocks([dock], [110], QtCore.Qt.Orientation.Vertical)
        self._update_actions()
        self._show_script()

    def refresh_colors(self) -> None:
        """Draw the views, the bars of the tabs of results and the dialogs
        open again in the colours of the mode of the app."""
        self.events_tab.refresh_colors()
        self.ert_view.refresh_colors()
        self.template_view.refresh_colors()
        for form in (self.ert_form, self.template_form):
            form.event_types.refresh_colors()
        for bar in self.bars.values():
            bar.refresh_colors()
        for dialog in (self.save_dialog, self.export_dialog):
            if dialog is not None:
                dialog.refresh_colors()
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
        self.recordings_grid = RecordingsGrid()
        self.recordings_grid.levelToggled.connect(self._level_toggled)
        self.recordings_grid.recordingsToggled.connect(self._recordings_toggled)
        self.recordings_grid.chosen.connect(self.choose_recording)
        self.recordings_grid.levelsChanged.connect(self._grid_levels_changed)
        layout.addWidget(self.recordings_grid, 1)
        # the time of each recording that is analysed
        self.whole_time = QtWidgets.QRadioButton("the whole of each recording")
        self.part_time = QtWidgets.QRadioButton("from")
        self.whole_time.setChecked(True)
        self.time_from = QtWidgets.QLineEdit()
        self.time_to = QtWidgets.QLineEdit()
        for field, text in ((self.time_from, "the start"), (self.time_to, "the end")):
            field.setPlaceholderText(text)
            field.setMaximumWidth(80)
            field.setToolTip("Minutes from the start of each recording; empty: from its start or to its end")
            field.editingFinished.connect(self._time_changed)
        self.part_time.toggled.connect(self._time_changed)
        self.time_message = QtWidgets.QLabel("")
        self.time_message.setStyleSheet(error_style())
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Analyse"))
        row.addWidget(self.whole_time)
        row.addStretch(1)
        layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addSpacing(48)
        row.addWidget(self.part_time)
        row.addWidget(self.time_from)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.time_to)
        row.addWidget(QtWidgets.QLabel("min"))
        row.addStretch(1)
        layout.addLayout(row)
        layout.addWidget(self.time_message)
        return tab

    def _result_tab(self, view, form, kind: str, text: str) -> QtWidgets.QWidget:
        """A tab of the results: its result bar on top, then the view and
        the form of its run beside it."""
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
        fit = lambda: scroll.setMinimumWidth(  # noqa: E731
            pane.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
        )
        fit()
        # as wide as the table of the types, which grows with the baselines
        form.event_types.checks.changed.connect(fit)
        if isinstance(form, ErtForm):
            form.method.currentIndexChanged.connect(lambda _: fit())
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(view)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        split.setSizes([800, 300])
        # the bar spans the tab, above the view and the form, so that it
        # stays when the forms fold away
        bar = ResultBar(_RUN_NAMES[kind])
        bar.saveClicked.connect(lambda: self.open_save_dialog(kind))
        bar.exportClicked.connect(lambda: self.open_export_dialog(kind))
        bar.runClicked.connect(lambda: self.run(kind))
        bar.showSavedClicked.connect(lambda: self._show_saved(kind))
        self.bars[kind] = bar
        tab = QtWidgets.QWidget()
        tab_layout = QtWidgets.QVBoxLayout(tab)
        tab_layout.setContentsMargins(0, 4, 0, 0)
        tab_layout.setSpacing(4)
        tab_layout.addWidget(bar)
        tab_layout.addWidget(split, 1)
        return tab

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
        self._types_opt_in = True
        self._types_seen = set()
        self.excluded_levels = {}
        self.excluded_recordings = set()
        self.stretches = []
        self.time_range = None
        self._set_time_fields()
        self._trail = None
        # a project opened: the types of the events files and of the ERTs
        # are opt-in again, as they are not when the project is read again
        self._checks_source = None
        self.cancel_edit()
        self._saved_names = {}
        self._select_pending = None
        for kind in _KINDS:
            self._show(kind, None)
        self.refresh()
        logger.info(f"Opened the project {self.dataset.root} for event extraction.")
        self.projectOpened.emit(str(self.dataset.root))

    @property
    def root(self):
        return None if self.dataset is None else self.dataset.root

    def refresh(self, force: bool = True) -> None:
        """Read the derivatives and the analyses of the project again.

        Args:
            force: Read the derivative chosen again in any case. Without
                it (the tab shown again), the derivative is read again
                only when what it was read from changed on disk
                (``Dataset.derivative_state``): the steps, the views and
                the zoom stay as they are otherwise.
        """
        if self.dataset is None:
            return
        self.read_columns()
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
        if force or not self._read_unchanged():
            self.choose_derivative()
        self.refresh_analyses()

    def read_columns(self) -> None:
        """Read the columns of the recordings of the project again: the
        templates can name them as levels."""
        columns = []
        if self.dataset is not None:
            try:
                columns = self.dataset.load_columns()
            except ValueError as e:  # what does not load is said, not raised
                logger.warning(f"The columns of the recordings do not load: {e}")
        self.columns = columns
        self.template_form.set_columns(columns)
        self.update_stale()

    def _read_unchanged(self) -> bool:
        """Whether the derivative chosen is the one read last, and what it
        was read from is as it was then."""
        name = self.derivative_box.currentText()
        if self.derivative is None or self._read_print is None or name != self.derivative.name:
            return False
        started = time.perf_counter()
        same = self.dataset.derivative_state(name) == self._read_print
        logger.debug(f"The derivative checked in {time.perf_counter() - started:.2f} s: "
                     f"{'unchanged' if same else 'changed'}.")
        return same

    def choose_derivative(self, name: str | None = None) -> None:
        """Read a derivative: its recordings, signals and events."""
        if name is not None:
            self.derivative_box.setCurrentText(name)
            return
        self.derivative = None
        self._view_trace = None
        self._view_events = []
        self._trail = None
        self._trail_job = None
        self._rejected = None
        self._raw_counts = {}
        self.cancel_edit()
        name = self.derivative_box.currentText()
        source = (None if self.dataset is None else str(self.dataset.root), name)
        another = source != self._checks_source
        if another:
            # the types of another derivative are opt-in for the ERTs again
            self._checks_source = source
            self.ert_form.checks.reset()
        signal = self.signal_box.currentText()
        self.signal_box.blockSignals(True)
        self.signal_box.clear()
        self._read_print = None
        if self.dataset is not None and name:
            try:
                # taken before the read: a file changed during it is read
                # again the next time
                fingerprint = self.dataset.derivative_state(name)
                self.derivative = self.dataset.derivative(name)
                self._read_print = fingerprint
            except Exception as e:  # what does not load is shown, not raised
                self._data_error(f"The derivative {name!r} does not load: {e}")
        if self.derivative is not None:
            raw = self.derivative.events.index.get_level_values("event_id").value_counts()
            self._raw_counts = {name: int(n) for name, n in sorted(raw.items())}
        # another derivative without steps starts with no type checked
        self._raw_types_read(fresh=another and not self.steps)
        if self.derivative is not None:
            self.signal_box.addItems(self.derivative.signals)
            if signal in self.derivative.signals:
                self.signal_box.setCurrentText(signal)
            try:
                self._rejected = rejected_intervals(self.derivative)
            except Exception as e:  # what does not load is shown, not raised
                logger.warning(f"The rejected data of {name!r} does not load: {e}")
                self._rejected = {}
            self.recordings_grid.set_keys(self._recording_keys())
            self._set_rows()
            self._show_recordings()
        else:
            self.recordings_grid.set_keys([])
            self._set_rows()
            self.recording_view.set_recordings([])
            if self.dataset is not None and not name:
                self._data_error("The project has no derivative of preprocessed recordings.")
        self.signal_box.blockSignals(False)
        self.check_data()
        self._feed_panels(fs=True)
        self.update_events()
        if self._trail_job is not None:
            # the steps run in a thread: the raster has not the end of the
            # sessions yet, so it zooms once their events are first drawn
            self._zoom_pending = True
        else:
            self.events_tab.zoom_default()

    def _data_changed(self) -> None:
        self.check_data()
        self._feed_panels(fs=True)
        self.update_recording_view()

    def _recording_changed(self) -> None:
        rec = self.recording_view.current()
        key = None if rec is None else astuple(rec)
        self.events_tab.raster.set_current(key)
        self.recordings_grid.select(key)
        self.update_recording_view()

    def choose_recording(self, key) -> None:
        """Draw a recording (the tuple of its names) under the views, and
        mark its row in the raster and its cell in the grid."""
        if key is None:
            return
        key = tuple(key)
        self.recording_view.choose(RecordingId(*key))
        self.events_tab.focus(key)
        self.recordings_grid.select(key)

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
        # the recordings that the grid keeps
        derivative = self.kept_derivative()
        n_out = self._n_recordings(self.derivative) - self._n_recordings(derivative)
        out = f" ({n_out} left out)" if n_out else ""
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
        """The steps, and the event types, the recordings and the time left
        out that the derivative holds."""
        types, levels = self.excluded_types, self.excluded_levels
        recordings, stretches = self.excluded_recordings, self.stretches
        if self.derivative is not None:
            types = types & set(self.raw_types())
            held = self._all_values()
            levels = {name: values & held.get(name, set()) for name, values in levels.items()}
            keys = set(self._recording_keys())
            recordings = recordings & keys
            stretches = [s for s in stretches if s[0] is None or tuple(s[0]) in keys]
        return EventsRecipe(
            self.steps, exclude_types=types,
            exclude_levels={name: sorted(values) for name, values in levels.items() if values},
            exclude_recordings=sorted(recordings),
            exclude_stretches=stretches,
            time_range=self.time_range,
        )

    def set_events_recipe(self, recipe: EventsRecipe) -> None:
        """Put an events recipe into the Events tab and the Data pane: the
        types of the events files checked are those it does not leave
        out, and a type read later comes checked, as its script keeps it."""
        self.cancel_edit()
        self.steps = list(recipe.steps)
        self.excluded_types = set(recipe.exclude_types)
        self._types_opt_in = False
        self.excluded_recordings = {tuple(r) for r in recipe.exclude_recordings}
        self.stretches = list(recipe.exclude_stretches)
        self.time_range = recipe.time_range
        self._set_time_fields()
        self.set_excluded_levels(recipe.levels())

    def kept_derivative(self):
        """The derivative without the recordings left out, or None."""
        if self.derivative is None:
            return None
        return self.events_recipe().kept(self.derivative)

    def _recording_index(self) -> pd.MultiIndex:
        return self.derivative.recordings.index.droplevel("signal").unique()

    def _recording_keys(self) -> list:
        """The recordings of the derivative, as the tuples of their names."""
        if self.derivative is None:
            return []
        return [tuple(k) for k in self._recording_index()]

    def _is_out(self, key) -> bool:
        """Whether a recording is left out, one by one or by a value."""
        if key in self.excluded_recordings:
            return True
        return any(key[_LEVELS.index(n)] in values for n, values in self.excluded_levels.items())

    def _left_out(self) -> list:
        return [k for k in self._recording_keys() if self._is_out(k)]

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
        return list(self._raw_counts)

    def _short(self, key) -> str:
        """A recording by the names that tell the recordings apart."""
        varied = self.recordings_grid.varied() or ["subject"]
        return " · ".join(str(key[_LEVELS.index(n)]) for n in varied)

    # the grid of the recordings and the time analysed

    def _set_rows(self) -> None:
        """The rows of the raster, in the order of the grid."""
        self.events_tab.set_rows(self.recordings_grid.order(), self.recordings_grid.levels(), self._short)

    def _grid_levels_changed(self) -> None:
        self._set_rows()
        self._show_grid()
        self.redraw_raster()
        self.events_tab.zoom_default()

    def _level_toggled(self, name: str, value: str, kept: bool) -> None:
        values = self.excluded_levels.setdefault(name, set())
        if kept:
            values.discard(value)
        else:
            values.add(value)
        self._recordings_changed()

    def _recordings_toggled(self, keys, kept: bool) -> None:
        keys = {tuple(k) for k in keys}
        if kept:
            self.excluded_recordings -= keys
        else:
            self.excluded_recordings |= keys
        self._recordings_changed()

    def _recordings_changed(self) -> None:
        self._show_recordings()
        self.check_data()
        self._feed_panels(fs=True)
        self.update_events()

    def _raw_types_read(self, fresh: bool) -> None:
        """The checks of the types of the events files just read: with
        ``fresh`` none is checked; otherwise the checks stay, and while
        the types are opt-in a type not seen before comes unchecked."""
        raw = set(self._raw_counts)
        if fresh:
            self._types_opt_in = True
            self.excluded_types = set(raw)
            self._types_seen = set(raw)
        elif self._types_opt_in:
            self.excluded_types |= raw - self._types_seen
            self._types_seen |= raw

    def types_opt_in(self) -> bool:
        """Whether a type of the events files read later comes unchecked
        (no saved recipe was put in), rather than checked."""
        return self._types_opt_in

    def set_excluded_types(self, types) -> None:
        """Leave out the events of these types of the events files, and
        keep those of the others."""
        self.excluded_types = set(types)
        self.update_events()

    def keep_every_type(self, kept: bool = True) -> None:
        """Check (keep) or uncheck (leave out) every type of the events
        files."""
        raw = set(self.raw_types())
        if kept:
            self.excluded_types -= raw
        else:
            self.excluded_types |= raw
        self.update_events()

    def set_type_kept(self, name: str, kept: bool) -> None:
        """Keep the events of a type of the events files, or leave them out."""
        if kept:
            self.excluded_types.discard(name)
        else:
            self.excluded_types.add(name)
        self.update_events()

    def set_excluded_levels(self, levels: dict) -> None:
        """Leave out the recordings that have these values of their names
        (a dict of a name to one value or several), with their events and
        their data, and keep the others."""
        self.excluded_levels = {
            name: {values} if isinstance(values, str) else set(values)
            for name, values in levels.items()
        }
        self._recordings_changed()

    def set_excluded_recordings(self, keys) -> None:
        """Leave out these recordings (tuples of their names), with their
        events and their data, besides those left out by their names."""
        self.excluded_recordings = {tuple(k) for k in keys}
        self._recordings_changed()

    def set_time_range(self, time_range) -> None:
        """Analyse ``(start, end)`` in seconds of each recording, either end
        None; None for the whole of each."""
        self.time_range = None if time_range is None else tuple(time_range)
        self._set_time_fields()
        self.update_events()

    def _set_time_fields(self) -> None:
        span = self.time_range
        fields = (self.whole_time, self.part_time, self.time_from, self.time_to)
        for field in fields:
            field.blockSignals(True)
        self.part_time.setChecked(span is not None)
        self.whole_time.setChecked(span is None)
        for field, value in ((self.time_from, None if span is None else span[0]),
                             (self.time_to, None if span is None else span[1])):
            field.setText("" if value is None else f"{value / 60:g}")
        for field in fields:
            field.blockSignals(False)
        self.time_message.setText("")

    def _time_changed(self, *_) -> None:
        span = None
        if self.part_time.isChecked():
            try:
                start, end = _minutes(self.time_from.text()), _minutes(self.time_to.text())
                span = EventsRecipe(time_range=(start, end)).time_range
            except (TypeError, ValueError) as e:
                self.time_message.setText(str(e))
                return
        self.time_message.setText("")
        if span != self.time_range:
            self.time_range = span
            self.update_events()

    def _show_grid(self, counts: pd.DataFrame | None = None) -> None:
        """The events of each recording after the steps, in the grid."""
        if counts is None:
            frame = None if self._trail is None or not self._trail.frames else self._trail.frames[-1]
            counts = None if frame is None else event_counts(frame)
        totals = {} if counts is None else {tuple(k): int(v) for k, v in counts.sum(axis=1).items()}
        values = {k: totals.get(k, 0) for k in self._recording_keys()}
        notes = {}
        for key, spans in (self._rejected or {}).items():
            seconds = float(np.sum(np.diff(np.asarray(spans, dtype=float).reshape(-1, 2), axis=1)))
            if seconds > 0:
                notes[tuple(key)] = f"{seconds:.0f} s of data rejected in preprocessing"
        for rec, start, end, reason in self.stretches:
            for key in (self._recording_keys() if rec is None else [tuple(rec)]):
                text = f"{end - start:.0f} s left out{f' ({reason})' if reason else ''}"
                notes[key] = f"{notes[key]}; {text}" if key in notes else text
        for step in self.steps:
            if isinstance(step, LeaveOutEvents):
                for rec, name, onsets, reason in step.picks:
                    key = tuple(rec)
                    text = f"{len(onsets)} {name} left out by hand{f' ({reason})' if reason else ''}"
                    notes[key] = f"{notes[key]}; {text}" if key in notes else text
        self.recordings_grid.show_counts(values, self.excluded_levels, self.excluded_recordings, notes)

    # the events, step by step

    def _types_before(self, index: int) -> list:
        """The event types that step ``index`` (from 0) is given."""
        self.wait_for_events()
        frame = None if self._trail is None else self._trail.after(index)
        if frame is None:
            return []
        return sorted(set(frame.index.get_level_values("event_id")))

    def _type_colors(self, trail) -> dict:
        """The colour of each type: those after the steps by their place
        among them, sorted, as the other views colour them; then the others."""
        last = trail.frames[-1] if trail.frames else None
        names = [] if last is None else sorted(set(last.index.get_level_values("event_id")))
        colors_of = {name: type_color(i) for i, name in enumerate(names)}
        others = set(self.raw_types())
        for frame in trail.frames:
            others |= set(frame.index.get_level_values("event_id").unique())
        for i, name in enumerate(sorted(others - set(names))):
            colors_of[name] = type_color(len(names) + i)
        return colors_of

    def _traced_fitted(self) -> tuple:
        """The types the ERTs cut and the templates fit, each None when it
        is every type."""
        def taken(checks) -> set | None:
            checked = set(checks.checked())
            return None if checked >= set(checks.windows.types()) else checked

        return taken(self.ert_form.checks), taken(self.template_form.checks)

    def _show_taken(self, recipe=None, trail=None, counts=None) -> None:
        """Show in the Events tab the types that the ERTs cut and the
        templates fit, when they changed: with the events shown, or
        those of the last call."""
        if recipe is not None:
            self._taken_of = (recipe, trail, counts)
        if self._taken_of is None or self.derivative is None:
            return
        taken = self._traced_fitted()
        if taken == self._taken_shown:
            return
        self._taken_shown = taken
        recipe, trail, counts = self._taken_of
        traced, fitted = taken
        n_kept = self._n_recordings(self.derivative) - len(self._left_out())
        tab = self.events_tab
        tab.set_types_table(trail, self._origins, self._colors, n_kept, traced, fitted, counts=counts)
        tab.set_accounting(self.derivative, recipe, trail, self._origins, self._rejected, traced, fitted)

    # the events of a derivative with more events than this go through the
    # steps in a thread, so that the window answers meanwhile
    BACKGROUND_EVENTS = 40_000

    def update_events(self) -> None:
        """Run the steps, and show them with the events after each."""
        tab = self.events_tab
        self._events_now = None
        self._taken_of = None
        if self.derivative is None:
            self._trail = None
            self._trail_job = None
            self._origins = {}
            tab.set_steps(self.steps, None, {})
            tab.types_card.set_types({}, set(), {}, 0)
            tab.set_types_table(None, {}, {}, 0, None, None)
            tab.set_stretches([])
            tab.set_accounting(None, None, None, {}, None, None, None)
            self.counts_model.set_frame(None)
            self.events_message.setText("")
            self.recordings_grid.show_counts({}, {}, set(), {})
            self.windows.set_types([])
            self._feed_panels(events=True)
            self.redraw_raster()
            self.update_stale()
            self.update_recording_view()
            return
        recipe = self.events_recipe()
        if len(self.derivative.events) <= self.BACKGROUND_EVENTS:
            self._show_events(recipe, step_trail(recipe, self.derivative.events, start=self._trail))
            return
        # the steps as they are now, without their counts, until the run is done
        self._trail_n += 1
        future = self._trail_threads.submit(step_trail, recipe, self.derivative.events, start=self._trail)
        self._trail_job = (self._trail_n, self.derivative, recipe, future)
        tab.set_steps(self.steps, None, self._colors)
        tab.step_list.setEnabled(False)
        self.events_message.setStyleSheet("")
        self.events_message.setText("Going through the steps…")
        self.update_stale()

    def _check_trail(self) -> None:
        """Show the events of the run of the steps in a thread once it is done."""
        job = self._trail_job
        if job is None or not job[3].done():
            return
        self._trail_job = None
        n, derivative, recipe, future = job
        if n != self._trail_n or derivative is not self.derivative:
            return
        self.events_tab.step_list.setEnabled(True)
        try:
            trail = future.result()
        except Exception as e:  # what the steps refuse is shown, not raised in the poll
            self.events_message.setStyleSheet(_warning())
            self.events_message.setText(f"The steps fail: {type(e).__name__}: {e}")
            return
        self._show_events(recipe, trail)

    def wait_for_events(self) -> None:
        """Wait for the run of the steps in a thread, and show its events."""
        job = self._trail_job
        if job is not None:
            futures.wait([job[3]])
            self._check_trail()

    def _show_events(self, recipe: EventsRecipe, trail) -> None:
        """Show the events of a recipe, step by step."""
        tab = self.events_tab
        started = time.perf_counter()
        self._trail = trail
        self._origins = type_origins(trail, recipe.steps)
        self._colors = colors_of = self._type_colors(trail)
        tab.step_list.setEnabled(True)
        tab.set_steps(self.steps, trail, colors_of)
        tab.types_card.set_types(
            self._raw_counts, set(recipe.exclude_types), colors_of, self._n_recordings(self.derivative),
        )
        frame = trail.frames[-1]
        if trail.failed is not None:
            self.events_message.setStyleSheet(error_style())
            self.events_message.setText(
                f"Step {trail.failed} fails: {trail.error} The counts are those before it."
            )
        else:
            self._events_now = frame
            # the types that the runs can take, with their numbers of
            # events; unchanged when a step fails
            counts = frame.index.get_level_values("event_id").value_counts()
            self.windows.set_types(sorted(counts.index), counts.to_dict())
            self.events_message.setStyleSheet("")
            excluded = recipe.exclude_types
            # the names of a few types left out, the number of many
            names = ", ".join(excluded) if len(excluded) <= 3 else _n(len(excluded), "type")
            left_out = f" ({names} left out)" if excluded else ""
            n_out = len(self._left_out())
            recordings = f" {_n(n_out, 'recording')} left out." if n_out else ""
            if self._raw_counts and set(excluded) >= set(self._raw_counts):
                self.events_message.setText(
                    f"No events: no type of the events files is checked.{recordings}"
                )
            else:
                self.events_message.setText(
                    f"{len(frame)} events of {frame.index.get_level_values('event_id').nunique()} "
                    f"types{left_out}.{recordings}"
                )
        counts = event_counts(frame)
        columns = list(self.counts_model.frame().columns)
        self.counts_model.set_frame(counts)
        # the widths stay while the types do: sizing 200 rows takes a while
        if list(counts.columns) != columns:
            self.counts_table.resizeColumnsToContents()
        self._show_grid(counts)
        self._taken_shown = None
        self._show_taken(recipe, trail, counts)
        tab.set_stretches(recipe.exclude_stretches)
        # the first draw after a derivative was read in a thread zooms to
        # the whole sessions; later draws keep the zoom
        self.redraw_raster(zoom=self._zoom_pending)
        self._zoom_pending = False
        self._feed_panels(events=True)
        logger.debug(f"The events shown in {time.perf_counter() - started:.2f} s.")
        self.update_stale()
        self.update_recording_view()

    def redraw_raster(self, zoom: bool = False) -> None:
        """Draw the raster of the sessions after the step chosen."""
        tab = self.events_tab
        trail = self._trail
        if self.derivative is None or trail is None:
            tab.clear_raster()
            return
        tab.draw_raster(
            self.derivative.events, trail.after(tab.after()), self._origins, self._rejected,
            trail.base, self._left_out(), self._colors, counts=self._raw_counts,
        )
        if zoom:
            tab.zoom_default()

    def raster_events(self) -> pd.DataFrame | None:
        """The events the raster shows: after the step chosen."""
        if self._trail is None:
            return None
        return self._trail.after(self.events_tab.after())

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

    # leaving out by hand

    def leave_out_picks(self, events, reason: str = "") -> None:
        """Leave out events picked in the raster, ``(recording, type,
        onset)`` of the events it shows, as the events of the events files
        they were made from: in the first step that leaves out events by
        hand, made first in the recipe when there is none. An event no
        such step is given (the end of a long event) goes into a step of
        its own after the step shown."""
        self.wait_for_events()
        if not events or self._trail is None:
            return
        if self._editing is not None and self._editing[0] == "LeaveOutEvents":
            at = self._editing[2]
            mapped, missing = map_picks(events, self._trail.after(at), self._origins)
            self.events_tab.editor.form.add(group_picks(mapped, reason))
            if missing:
                self.events_message.setText(
                    f"{_n(len(missing), 'event')} picked are not among the events the step is given."
                )
            return
        after = self.events_tab.after()
        steps = list(self.steps)
        hand = next((i for i, step in enumerate(steps) if isinstance(step, LeaveOutEvents)), None)
        mapped, missing = map_picks(events, self._trail.after(hand or 0), self._origins)
        shift = 0
        if mapped and hand is None:
            steps.insert(0, LeaveOutEvents(group_picks(mapped, reason)))
            shift = 1
        elif mapped:
            steps[hand] = LeaveOutEvents([*steps[hand].picks, *group_picks(mapped, reason)])
        if missing:
            steps.insert(after + shift, LeaveOutEvents(group_picks(missing, reason)))
        self.steps = steps
        self.update_events()
        # the same events shown, without those picked
        box = self.events_tab.after_box
        box.setCurrentIndex(box.findData(min(after + shift + bool(missing), len(steps))))

    def leave_out_stretches(self, stretches) -> None:
        """Leave out stretches of time, ``(recording, start, end, reason)``:
        their events and their data."""
        self.stretches = list(EventsRecipe(exclude_stretches=[*self.stretches, *stretches]).exclude_stretches)
        self.update_events()

    def remove_stretches(self, rows) -> None:
        """Keep again the stretches at these rows of the table."""
        shown = self.events_recipe().exclude_stretches
        doomed = {shown[r] for r in rows if 0 <= r < len(shown)}
        self.stretches = [s for s in self.stretches if s not in doomed]
        self.update_events()

    # a step edited beside its preview

    def edit_step(self, *, kind: str | None = None) -> bool:
        """Edit the selected step (``kind`` None) or a new one of ``kind``
        beside its preview, in the Events tab."""
        self.wait_for_events()
        if self.derivative is None or self._trail is None:
            return False
        index = self.step_list.currentRow()
        during = False
        if kind is None:
            if not 0 <= index < len(self.steps):
                return False
            step = self.steps[index]
            kind = type(step).__name__
            at = index
        else:
            if kind == "KeepEvents:during":
                kind, during = "KeepEvents", True
            step, index, at = None, None, len(self.steps)
        frame = self._trail.after(at)
        types = [] if frame is None else sorted(set(frame.index.get_level_values("event_id")))
        columns = [] if frame is None else [c for c in frame.columns if c != "duration"]
        tab = self.events_tab
        self.cancel_edit()
        tab.editor.open(kind, step, types, at, at + 1, columns=columns, short=self._short)
        form = tab.editor.form
        if during:
            long = sorted(tab.layers.spans) if tab.layers is not None else []
            form.insert(f'during("{long[0] if long else "CS"}")')
        form.changed.connect(self._preview_timer.start)
        self._editing = (kind, index, at)
        tab.side.setCurrentIndex(1)
        tab.center.setCurrentIndex({"FindEvents": 1, "KeepEvents": 2}.get(kind, 0))
        if kind == "LeaveOutEvents":
            tab.drag_box.setCurrentIndex(tab.drag_box.findData("pick"))
        self.preview_step()
        return True

    def finish_edit(self) -> bool:
        """Put the step edited into the recipe; False when its form does
        not read."""
        if self._editing is None:
            return False
        kind, index, at = self._editing
        try:
            step = self.events_tab.editor.value()
        except (ValueError, TypeError) as e:
            self.events_tab.editor.show_result(error=str(e))
            return False
        self.cancel_edit()
        if index is None:
            self.add_step(step, at)
        else:
            self.replace_step(index, step)
        self.step_list.setCurrentRow(at)
        return True

    def cancel_edit(self) -> None:
        """Close the step edited, and keep the recipe as it is."""
        self._editing = None
        self._preview_timer.stop()
        self._preview_n += 1
        self._preview_job = None
        tab = self.events_tab
        tab.side.setCurrentIndex(0)
        tab.center.setCurrentIndex(0)

    def preview_step(self, *, wait: bool = False) -> None:
        """Make the preview of the step edited, in a thread; ``wait`` waits
        for it (for scripts and tests)."""
        if self._editing is None or self._trail is None:
            return
        kind, index, at = self._editing
        editor = self.events_tab.editor
        try:
            step = editor.value()
        except (ValueError, TypeError) as e:
            editor.show_result(error=str(e))
            return
        before = self._trail.after(at)
        if before is None:
            editor.show_result(error="A step before it fails: it is given no events.")
            return
        data, fs = self._preview_data() if isinstance(step, KeepEvents) else (None, None)
        self._preview_n += 1
        future = self._preview_threads.submit(_preview, step, before, data, fs)
        self._preview_job = (self._preview_n, step, before, future)
        if wait:
            futures.wait([future])
            self._check_preview()
            data = self._data_jobs.get(self._data_key())
            if self._waiting_data and data is not None:
                futures.wait([data])
                self._waiting_data = False
                self.preview_step(wait=True)

    def _check_preview(self) -> None:
        job = self._preview_job
        if job is not None and job[3].done():
            self._preview_job = None
            n, step, before, future = job
            if n == self._preview_n and self._editing is not None:
                self._show_preview(step, before, future.result())
        if self._editing is not None and self._editing[0] == "KeepEvents":
            data = self._data_jobs.get(self._data_key())
            if data is not None and data.done() and self._waiting_data:
                self._waiting_data = False
                self.preview_step()

    def _data_key(self) -> tuple:
        name = None if self.derivative is None else self.derivative.name
        return (name, self.signal_box.currentText(), self.quantity_box.currentText())

    def _preview_data(self) -> tuple:
        """The traces of the recordings kept, for a preview, and their rate;
        (None, None) while they are read in a thread."""
        key = self._data_key()
        job = self._data_jobs.get(key)
        if job is None:
            name, signal, quantity = key
            job = self._data_threads.submit(
                _read_traces, self.derivative.dataset, name, self._recording_keys(), signal, quantity
            )
            # one set of traces is held at a time
            self._data_jobs = {key: job}
        if not job.done():
            self._waiting_data = True
            return None, None
        try:
            return job.result()
        except Exception as e:  # a file that does not load is shown, not raised
            logger.warning(f"The traces for the preview do not load: {e}")
            return {}, None

    def _show_preview(self, step, before, result: dict) -> None:
        kind, index, at = self._editing
        tab = self.events_tab
        editor = tab.editor
        script = "\n".join(step.code(at + 1))
        if result["error"]:
            editor.show_result(error=f"It fails: {result['error']}", script=script)
            return
        after = result["after"]
        a = before.index.get_level_values("event_id").value_counts()
        b = after.index.get_level_values("event_id").value_counts()
        changes = {n: int(b.get(n, 0)) - int(a.get(n, 0)) for n in sorted(set(a.index) | set(b.index))}
        changes = {n: d for n, d in changes.items() if d}
        what = ", ".join(f"{'+' if d > 0 else '−'}{abs(d):,} {n}" for n, d in
                         sorted(changes.items(), key=lambda x: -x[1])) or "no change"
        colors_of = dict(self._colors)
        for i, name in enumerate(sorted(set(b.index) - set(colors_of))):
            colors_of[name] = type_color(len(colors_of) + i)
        lines = [f"<b>What it does:</b> {what}."]
        rec = self.recording_view.current()
        if isinstance(step, FindEvents):
            summary = tab.find_preview.set_preview(
                before, after, step, colors_of, recording=None if rec is None else astuple(rec),
                short=self._short, preview=result.get("find"),
            )
            source, reference = names_text(step.source), names_text(step.reference)
            n, found = summary["sources"], summary["found"]
            share = f" ({100 * found / n:.0f}%)" if n else ""
            lines.append(f"{found:,} of {n:,} {source} found a {reference}{share}.")
            if summary["others"] is not None:
                lines.append(f"{summary['others']:,} {reference} were found by none.")
            if step.tolerance is not None and summary["beyond"]:
                lines.append(
                    f"{summary['beyond']:,} {source} had the {'next' if step.direction == 'forward' else 'last'} "
                    f"{reference} beyond {step.tolerance:g} s."
                )
            if summary["low"]:
                low = ", ".join(f"{self._short(k)} ({v:.0f}%)" for k, v in summary["low"][:6])
                lines.append(f"<span style='color:{_warning()}'>Few found in {low}.</span>")
        elif isinstance(step, KeepEvents):
            tab.keep_preview.set_preview(step, result["keep"], colors_of)
        editor.show_result(note=" ".join(lines), script=script)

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
        values = form.values()
        if kind == "templates":
            # the columns of the recordings that the pooling names
            values["columns"] = pooling_columns(values["pooling"], self.columns)
        return _KINDS[kind](
            signal,
            **values,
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
        if self.no_types():
            self._message(NO_TYPES, error=True)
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
        # the traces are cut wider than their windows, to be seen past them
        run = recipe.wide(self.ert_form.margin_value()).run if kind == "erts" else recipe.run
        job = self.pool.submit(run, derivative, progress=PROGRESS)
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
            result, wide = job.result, None
            if isinstance(recipe, ErtRecipe):
                # what is saved and exported is cut to the windows, as the
                # recipe and its script cut them
                wide, result = result, recipe.crop(result)
            self._show("erts" if isinstance(recipe, ErtRecipe) else "templates", {
                "recipe": recipe,
                "tables": recipe.tables(result),
                "result": result,
                "wide": wide,
                "derivative": derivative,
                "source": derivative.name,
                "analysis": None,
                "ran": datetime.datetime.now(),
                "fs": recipe.events.kept(derivative).fs(recipe.signal),
                "info": _fit_info(result.fit) if isinstance(recipe, TemplateRecipe) else None,
            })
        self._update_actions()

    # ------------------------------------------------------------------
    # The results of the tabs

    def _tab_of(self, kind: str) -> QtWidgets.QWidget:
        return self.ert_tab if kind == "erts" else self.template_tab

    def result_kind(self) -> str | None:
        """The kind of the tab of results on screen, ``"erts"`` or
        ``"templates"``; None on the Events and Script tabs."""
        widget = self.results.currentWidget()
        for kind in _KINDS:
            if widget is self._tab_of(kind):
                return kind
        return None

    def _kind_for(self, kind: str | None) -> str | None:
        """The kind given; None means that of the tab of results on
        screen, or else that of the only result there is (None when
        there are two or none)."""
        if kind is not None:
            if kind not in _KINDS:
                raise ValueError(f"A kind of result is one of {list(_KINDS)}, not {kind!r}.")
            return kind
        kind = self.result_kind()
        if kind is not None:
            return kind
        held = [k for k, result in self.tab_results.items() if result is not None]
        return held[0] if len(held) == 1 else None

    def tab_result(self, kind: str | None = None) -> dict | None:
        """The result held by a tab of results (see ``tab_results``): of
        ``kind``, or of the tab of results on screen, or else the only
        result there is; None when there is none."""
        kind = self._kind_for(kind)
        return None if kind is None else self.tab_results[kind]

    def _tab_changed(self, _index: int) -> None:
        """Another tab is on screen: a tab of results viewed now gives
        the Script tab its script and the trace of a recording its
        events."""
        kind = self.result_kind()
        if kind is None or kind == self._last_kind:
            return
        before = self.tab_results[self._last_kind]
        self._last_kind = kind
        self._show_script()
        if before is not None or self.tab_results[kind] is not None:
            self.update_recording_view()

    def _show(self, kind: str, result: dict | None) -> None:
        """Hold a result in the tab of ``kind`` and show it there, bringing
        the tab to the front; None clears the tab."""
        self.tab_results[kind] = result
        self.bars[kind].message("")
        # a result is judged against the forms when its recipe and its
        # derivative are known
        self._drawn.pop(kind, None)
        if result is None:
            (self.ert_view if kind == "erts" else self.template_view).clear()
        elif result["recipe"] is not None and result["derivative"] is not None:
            self._drawn[kind] = (result["recipe"], result["derivative"].name)
        self.update_stale()
        if result is not None:
            recipe, tables = result["recipe"], result["tables"]
            if kind == "erts":
                fs = result.get("fs") or _fs_of(tables["erts"])
                if fs is not None:
                    self.ert_view.set_erts(tables["erts"], fs, wide=result.get("wide"))
            else:
                # the colours of the event types are those of the trace below
                order = None
                if recipe is not None and self.derivative is not None:
                    events = self._events_of(recipe.events)
                    if events is not None:
                        order = sorted(set(events.index.get_level_values("event_id")))
                self.template_view.set_tables(tables, result.get("info"), order=order)
            # viewed last before the tab is shown, so that the tab shown
            # draws nothing twice
            self._last_kind = kind
            self.results.setCurrentWidget(self._tab_of(kind))
        self._show_script()
        self._update_actions()
        self.update_recording_view()

    def _show_script(self) -> None:
        """Show the script of the tab of results viewed last in the Script
        tab, saying whose it is."""
        kind = self._last_kind
        run = _RUN_NAMES[kind]
        result = self.tab_results[kind]
        script = None
        if result is not None:
            script = result.get("script")
            if script is None and result["recipe"] is not None and result["derivative"] is not None:
                script = result["script"] = result["recipe"].to_script(result["derivative"])
        if result is None:
            text = (f"No {run} are shown: the script of the {run} is shown here once they run "
                    f"or a saved analysis of them is opened.")
        elif script is None:
            text = f"The {run} shown have no script."
        else:
            text = f"The script of the {run} shown"
        self.script_label.setText(text)
        self.script.setPlainText(script or "")

    def _result_text(self, kind: str, result: dict) -> str:
        """What a result is, in the bar of its tab, as rich text: "ERTs of
        the dff of 'sig' on d · 3379 events of 2 types · ran 12:41"."""
        recipe = result["recipe"]
        head = "<b>ERTs</b>" if kind == "erts" else "<b>Templates</b>"
        if recipe is not None:
            head += f" of the {escape(recipe.quantity)} of {escape(repr(recipe.signal))}"
        if result.get("source"):
            head += f" on <i>{escape(result['source'])}</i>"
        parts = [head]
        # counted once: the bar is said again at every change of a form
        counts = result.get("counts")
        if counts is None:
            counts = result["counts"] = result_counts(result["tables"])
        if counts:
            parts.append(counts)
        if result.get("ran") is not None:
            parts.append(f"ran {when_text(result['ran'])}")
        elif result.get("saved") is not None:
            parts.append(f"saved {when_text(result['saved'])}")
        return " · ".join(parts)

    def _update_bar(self, kind: str, changes: list | None = None) -> None:
        """Say in the bar of a tab of results what it holds and its state.

        Args:
            kind: ``"erts"`` or ``"templates"``.
            changes: What changed since its result ran, as
                ``stale_changes`` gives it; None finds it.
        """
        bar = self.bars.get(kind)
        if bar is None:
            return
        result = self.tab_results[kind]
        if result is None:
            bar.show_none(_EMPTY_HINTS[kind])
            return
        if changes is None:
            changes = self.stale_changes(kind)
        stale = None
        if changes:
            stale = "the " + " and the ".join(_STALE_WHAT[c] for c in changes) + " changed"
        button = getattr(self, f"run_{kind}_button")
        bar.show_result(self._result_text(kind, result), name=result["analysis"],
                        opened=result["result"] is None, stale=stale, can_run=button.isEnabled())

    def stale_changes(self, kind: str) -> list:
        """What changed since the result drawn in the view of ``kind``
        (``"erts"`` or ``"templates"``) ran: some of ``"data"`` (the
        derivative, the signal, the quantity or the mixing of methods),
        ``"events"`` (the steps, or the types or the recordings left out),
        ``"form"`` (its run form, or a field of it that does not read)
        and, for the templates, ``"columns"`` (the columns of the
        recordings that its pooling names); [] when nothing did, or when
        the view shows no result with a recipe."""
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
        if kind == "templates" and pooling_columns(recipe.pooling, self.columns) != recipe.columns:
            changes.append("columns")
        return changes

    def update_stale(self) -> None:
        """Grey out a view whose result ran with other data, events or
        run form than those chosen now, and say which changed, there and
        in the bar of its tab."""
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
            self._update_bar(kind, changes)

    # ------------------------------------------------------------------
    # The windows on the panels of the traces

    def show_windows(self) -> None:
        """Show the windows of the event types on the panels of the view
        of the traces, to set them there."""
        self.results.setCurrentWidget(self.ert_tab)
        self.ert_view.show_windows()

    def _fs_now(self) -> float | None:
        """The sampling rate of the signal chosen in the recordings kept;
        None when it is not one."""
        derivative = self.kept_derivative()
        signal = self.signal_box.currentText()
        if derivative is None or signal not in derivative.signals:
            return None
        try:
            return float(derivative.fs(signal))
        except ValueError:
            return None

    def _feed_panels(self, *, fs=False, events=False, forms=False) -> None:
        """Give the panels of the view of the traces what changed: the
        sampling rate, the events after the steps, or the forms (the
        method and the margin of the traces, and where the bases of the
        templates put their functions). The form of the templates takes
        the sampling rate and the durations of the events, for its
        default bases."""
        panels = self.ert_view.panels
        if fs or events:
            rate = self._fs_now()
            events_now = self._events_now
            durations = {} if rate is None or events_now is None else fixed_durations(events_now, rate)
            self.template_form.set_context(rate, durations)
        if fs:
            panels.set_fs(self._fs_now())
        if events:
            panels.set_events(self._events_now)
        if forms or fs or events:
            panels.set_baselines_shown(self.ert_form.method.currentData() is not None)
            panels.set_margin(self.ert_form.margin_value())
            form = self.template_form
            panels.set_bases(form.bases.peaks(form.checks.checked()))

    def _windows_on_recording_changed(self) -> None:
        """The windows that the trace of a recording shows changed: the
        spans follow them, and the trace shows its events as spans once
        it is to show the windows."""
        shown = self.ert_view.recording_windows() is not None
        view = self.recording_view
        if shown and not self._spans_shown and view.events_shown_as() != "spans":
            self._spans_shown = True
            # the view draws again, with the spans
            view.set_events_shown_as("spans")
            return
        self._spans_shown = shown
        view.set_windows(self._span_windows(*self._view_windows))

    def _span_windows(self, recipe, types) -> dict | None:
        """The windows of the spans of the trace of a recording: those
        being set on the panels of the traces, or those of the result
        shown."""
        windows = self.ert_view.recording_windows()
        if windows is not None:
            return windows
        return _windows(recipe, types)

    # ------------------------------------------------------------------
    # The trace of a recording

    def _view_source(self):
        """The signal and quantity of the trace, the recipe whose events
        are drawn (None: the steps of the Events tab) and its tables: those
        of the result of the tab of results viewed last, when it was run
        on the chosen derivative."""
        shown = self.tab_results[self._last_kind]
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
        """The events of the derivative after a recipe; None when it fails.
        Those of the last two recipes are kept, so that the trace of a
        recording draws again at once when the other tab of results is
        viewed."""
        for derivative, known, events in self._view_events:
            if derivative is self.derivative and known == recipe:
                return events
        try:
            events = recipe.run(self.derivative)
        except Exception:
            events = None
        self._view_events = [(self.derivative, recipe, events), *self._view_events[:1]]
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
        self._view_windows = (recipe, types)
        view.draw(key, trace, own, label=f"{signal} {quantity}", types=types,
                  windows=self._span_windows(recipe, types), fit=fit, fit_label=fit_label,
                  info=" ".join([info, *notes]))

    # ------------------------------------------------------------------
    # Saving, export and the saved analyses

    def _none_to(self, kind: str | None, action: str) -> str:
        """Why there is no result of ``kind`` to save or export, in words."""
        if kind is None and all(result is not None for result in self.tab_results.values()):
            return (f"Both tabs of results hold a result: give the kind to {action}, \"erts\" or "
                    f"\"templates\", or show its tab.")
        run = "ERTs or the templates" if kind is None else _RUN_NAMES[kind]
        return f"Run the {run} first, or open a saved analysis of them."

    def _say(self, kind: str | None, text: str, error: bool = False) -> None:
        """Say what a save or an export did: in the bar of its tab, or
        under the progress without one."""
        if kind is None:
            self._message(text, error=error)
        else:
            self.bars[kind].message(text, error=error)

    def save_analysis(self, name: str, kind: str | None = None, overwrite: bool = False) -> bool:
        """Save the result of a tab of results, as it ran, as an analysis
        of the project (``derivatives/<name>/``), without the dialog.

        Args:
            name: The name of the analysis.
            kind: ``"erts"`` or ``"templates"``; None for the tab of
                results on screen, or else the only result there is.
            overwrite: Whether to replace a saved analysis of that name.

        Returns:
            Whether it saved; the bar of the tab says why not.
        """
        kind = self._kind_for(kind)
        error = self._save(kind, name, overwrite)
        if error is not None:
            self._say(kind, error, error=True)
            return False
        return True

    def _save(self, kind: str | None, name: str, overwrite: bool) -> str | None:
        """Save the result of the tab of ``kind`` as ``name``; the error
        in words, or None when it saved. A save lists the analyses again
        and selects it there, and the bar says it is saved."""
        result = None if kind is None else self.tab_results[kind]
        if result is None:
            return self._none_to(kind, "save")
        if result["result"] is None:
            return (f"These {_RUN_NAMES[kind]} are a saved analysis opened: run them again to "
                    f"save a new result.")
        name = (name or "").strip()
        if not name:
            return "Name the analysis."
        try:
            folder = result["recipe"].save_analysis(
                result["derivative"], result["result"], name, overwrite=overwrite
            )
        except FileExistsError:
            return f"The analysis {name!r} exists: give another name, or replace it."
        except (ValueError, OSError) as e:
            # a name the folder cannot have, too
            return str(e)
        logger.info(f"Saved the analysis {name} in {folder}.")
        name = folder.name
        # a result of the other tab saved as that name is no longer what
        # its folder holds
        for other, held in self.tab_results.items():
            if other != kind and held is not None and held["result"] is not None \
                    and held["analysis"] == name:
                held["analysis"] = None
                self._update_bar(other)
        result["analysis"] = name
        self._saved_names[kind] = name
        self._update_bar(kind)
        self.bars[kind].message(f"Saved in {folder}.")
        self._select_pending = name
        self.refresh_analyses()
        return None

    def _existing_analysis(self, name: str) -> str | None:
        """The warning of the Save dialog when ``name`` is that of a saved
        analysis, as rich text: what it holds and when it was saved; None
        for a free name."""
        if self.dataset is None or name not in self.dataset.analyses():
            return None
        try:
            analysis = self.dataset.load_analysis(name, tables=False)
        except (FileNotFoundError, ValueError, KeyError) as e:
            detail = f"it does not read: {escape(str(e))}"
        else:
            kind = (analysis.recipe or {}).get("type")
            detail = _RECIPE_RESULTS.get(kind, "of no recipe of the app")
            if analysis.saved is not None:
                detail += f", saved {when_text(analysis.saved)}"
        return (f"⚠ An analysis named <b>{escape(name)}</b> exists ({detail}). Saving "
                f"replaces it. Change the name to keep both.")

    def open_save_dialog(self, kind: str | None = None) -> SaveDialog | None:
        """Open the Save dialog of the result of a tab of results: of
        ``kind``, or of the tab on screen. It does not wait: the dialog
        saves when its button is clicked (``SaveDialog.try_save``). None
        when the tab holds no run to save."""
        kind = self._kind_for(kind)
        result = None if kind is None else self.tab_results[kind]
        if self.dataset is None or result is None or result["result"] is None:
            return None
        run, long = _RUN_NAMES[kind], _LONG_NAMES[kind]
        recipe, source = result["recipe"], result["source"]
        name = self._saved_names.get(kind) or f"{kind}-{recipe.signal}"
        files = [(f"{table}.parquet", text) for table, text in table_notes(result["tables"])]
        form = "ERT form" if kind == "erts" else "form of the templates"
        written = "erts.parquet" if kind == "erts" else "the tables"
        files += [
            ("analysis.json",
             f"the recipe: the {recipe.quantity} of {recipe.signal!r} from {source}, the "
             f"recordings and types used, the event steps, the windows and the {form}; and a "
             f"fingerprint of each recording, so that the analysis is marked stale when one "
             f"changes"),
            ("script.py", f"makes {written} again from the project, without the app"),
            ("dataset_description.json", f"marks the folder as a BIDS derivative of {source}"),
        ]
        if kind == "erts":
            left_out = ("Not saved: the view settings (Show, Mean over, Band), the margin past "
                        "the windows, and the templates, which are saved from their own tab.")
        else:
            left_out = ("Not saved: the view settings, and the ERTs, which are saved from their "
                        "own tab.")
        changes = self.stale_changes(kind)
        stale = None
        if changes:
            what = " and the ".join(_STALE_WHAT[c] for c in changes)
            stale = (f"These {run} are out of date: the {what} changed since they ran. They are "
                     f"saved as they ran, with the recipe they ran with, not the forms as they "
                     f"are now.")
        dialog = SaveDialog(
            self,
            title=f"Save the {long}",
            intro=(f"Saves these {run} as an <b>analysis</b> of the project: a folder that holds "
                   f"the result, how it was made and a script that makes it again. It is listed "
                   f"under <b>Saved analyses</b>, and opening it there shows it again and puts "
                   f"its settings back into the forms."),
            name=name,
            folder=QtCore.QDir.toNativeSeparators(str(self.dataset.root / "derivatives") + "/"),
            files=files,
            left_out=left_out,
            stale=stale,
            existing=self._existing_analysis,
            save=lambda name, overwrite: self._save(kind, name, overwrite),
        )
        self._keep_dialog("save_dialog", dialog)
        return dialog

    def _keep_dialog(self, attribute: str, dialog: QtWidgets.QDialog) -> None:
        """Open a dialog without waiting for it, and hold it as
        ``attribute`` until it closes."""
        old = getattr(self, attribute)
        if old is not None:
            old.reject()
        setattr(self, attribute, dialog)

        def finished(_):
            if getattr(self, attribute) is dialog:
                setattr(self, attribute, None)
            dialog.deleteLater()

        dialog.finished.connect(finished)
        dialog.open()

    def save_shortcut(self) -> None:
        """Ctrl+S: open the Save dialog of the tab of results on screen,
        when it has a run to save; nothing on the Events and Script tabs."""
        kind = self.result_kind()
        if kind is not None and self.bars[kind].save_button.isEnabled():
            self.open_save_dialog(kind)

    def export(self, folder, kind: str | None = None, fmt: str | None = None) -> list:
        """Write the tables of the result of a tab of results, their recipe
        (``recipe.json``) and a script that writes them (``script.py``)
        into ``folder``, without the dialog.

        Args:
            folder: The folder; made if it is not there.
            kind: ``"erts"`` or ``"templates"``; None for the tab of
                results on screen, or else the only result there is.
            fmt: A format of ``export.FORMATS``; None for that of the
                last export, at first parquet.

        Returns:
            The files written; none when nothing was exported, and the
            bar of the tab says why.
        """
        kind = self._kind_for(kind)
        written, error = self._export(kind, folder, fmt)
        if error is not None:
            self._say(kind, error, error=True)
        return written

    def _export(self, kind: str | None, folder, fmt: str | None) -> tuple:
        """Export the result of the tab of ``kind``: the files written,
        and the error in words or None."""
        result = None if kind is None else self.tab_results[kind]
        if result is None:
            return [], self._none_to(kind, "export")
        if not str(folder).strip():
            return [], "Choose a folder."
        fmt = fmt or self._export_format
        recipe = result["recipe"]
        script, note = None, ""
        if recipe is not None and result["derivative"] is not None:
            try:
                script = recipe.to_script(result["derivative"], folder)
            except ValueError as e:
                note = f"; no script is exported: {e}"
        try:
            written = _export.export(
                folder,
                result["tables"],
                recipe=None if recipe is None else recipe_to_dict(recipe),
                script=script,
                fmt=fmt,
            )
        except (OSError, ValueError) as e:
            return [], f"The export failed: {e}"
        self._export_format, self._export_folder = fmt, str(folder)
        self.bars[kind].message(f"Exported {len(written)} files into {folder}{note}.", error=bool(note))
        return written, None

    def open_export_dialog(self, kind: str | None = None) -> ExportDialog | None:
        """Open the Export dialog of the result of a tab of results: of
        ``kind``, or of the tab on screen. It does not wait: the dialog
        exports when its button is clicked (``ExportDialog.try_export``).
        None when the tab holds no result."""
        kind = self._kind_for(kind)
        result = None if kind is None else self.tab_results[kind]
        if result is None:
            return None
        run, long = _RUN_NAMES[kind], _LONG_NAMES[kind]
        extra = []
        if result["recipe"] is not None:
            extra.append("recipe.json")
            if result["derivative"] is not None:
                extra.append("script.py")
        dialog = ExportDialog(
            self,
            title=f"Export the {long}",
            intro=(f"Writes the tables of these {run}, their recipe and a script that writes "
                   f"them there again into a folder, for other programs. The folder is not "
                   f"part of the project: to keep the {run} with the project, save them."),
            tables=list(result["tables"]),
            extra=extra,
            folder=self._export_folder,
            fmt=self._export_format,
            export=lambda folder, fmt: self._export(kind, folder, fmt)[1],
        )
        self._keep_dialog("export_dialog", dialog)
        return dialog

    def _show_saved(self, kind: str) -> None:
        """Select the analysis that the result of a tab is saved as in the
        list of the saved analyses."""
        result = self.tab_results[kind]
        if result is not None and result["analysis"] is not None:
            self.select_analysis(result["analysis"])

    def select_analysis(self, name: str) -> bool:
        """Select a saved analysis in their list; one not listed yet is
        selected once the list is made again."""
        if self._select_row(name):
            self._select_pending = None
            self.analyses_table.setFocus()
            return True
        self._select_pending = name
        self.refresh_analyses()
        return False

    def _select_row(self, name: str) -> bool:
        """Select the row of a saved analysis in their list, if it is
        there."""
        frame = self.analyses_model.frame()
        rows = [] if frame.empty else [i for i, n in enumerate(frame["analysis"]) if n == name]
        if not rows:
            return False
        self.analyses_table.selectRow(rows[0])
        self.analyses_table.scrollTo(self.analyses_model.index(rows[0], 0))
        return True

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
        self.analyses_message.setText(
            f"{len(frame)} {'analysis' if len(frame) == 1 else 'analyses'}." if len(frame)
            else "No analysis is saved."
        )
        # an analysis just saved, or asked for, is selected once listed;
        # the wait ends with the last list made
        pending = self._select_pending
        if pending is not None and (self._select_row(pending) or not self._list_again):
            self._select_pending = None

    def wait_for_analyses(self, timeout: float = 60.0) -> None:
        """Wait until the list of the saved analyses is shown (for scripts
        and tests)."""
        while self._listing is not None:
            self._listing.result(timeout)
            self.poll()

    def open_analysis(self, name) -> bool:
        """Show a saved analysis in the tab of its kind, and put its recipe
        into the forms."""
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
        kind = _kind_of(recipe, analysis.tables)
        if kind is None:
            self.analyses_message.setText(
                f"The analysis {name!r} holds neither ERTs nor templates: the app does not show it."
            )
            return False
        derivative = None
        if analysis.source in self.dataset.derivatives():
            self.choose_derivative(analysis.source)
            derivative = self.derivative
        if isinstance(recipe, (ErtRecipe, TemplateRecipe)):
            self.signal_box.setCurrentText(recipe.signal)
            self.quantity_box.setCurrentText(recipe.quantity)
            self.mixed.setChecked(recipe.mixed_methods == "allow")
            self.set_events_recipe(recipe.events)
            form = self.ert_form if isinstance(recipe, ErtRecipe) else self.template_form
            form.set_recipe(recipe)
        fs = None
        if derivative is not None and recipe is not None and hasattr(recipe, "signal"):
            try:
                fs = recipe.events.kept(derivative).fs(recipe.signal)
            except (KeyError, ValueError):
                fs = None
        self._show(kind, {
            "recipe": recipe,
            "tables": analysis.tables,
            "result": None,
            "derivative": derivative,
            "source": analysis.source,
            "analysis": name,
            "saved": analysis.saved,
            "fs": fs,
            "info": {"saved with behapy": analysis.behapy_version, "source": analysis.source},
            "script": analysis.script,
        })
        self._saved_names[kind] = name
        return True

    # ------------------------------------------------------------------
    # The workers

    def unchecked_erts(self) -> bool:
        """Whether the ERTs have event types to cut and none is checked."""
        checks = self.ert_form.checks
        return bool(checks.windows.types()) and not checks.checked()

    def no_types(self) -> bool:
        """Whether the events after the steps have no type to cut or fit:
        none of the events files is checked, say."""
        return self.derivative is not None and not self.windows.types()

    def _update_actions(self) -> None:
        running = self.job is not None and not self.job[0].finished
        ready = self.derivative is not None
        for kind in _KINDS:
            button = getattr(self, f"run_{kind}_button", None)
            if button is None:
                continue
            # a run says why it cannot run: no types after the steps, or
            # none checked to cut
            if ready and self.no_types():
                text, tip = USE_TYPES, (
                    "The events after the steps have no type: check the types of the events "
                    "files to use, in Events files on the Events tab"
                )
            elif kind == "erts" and ready and self.unchecked_erts():
                text, tip = CHECK_TYPES, "Check the types in the table above; each is cut around its events"
            else:
                text, tip = _RUN_TEXTS[kind], ""
            button.setText(text)
            button.setToolTip(tip)
            button.setEnabled(ready and not running and text == _RUN_TEXTS[kind])
        self.cancel_button.setEnabled(running)
        # the bars: "Run again" follows the run buttons
        for kind in _KINDS:
            self._update_bar(kind)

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
        self._check_trail()
        self._check_preview()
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
        self._trail_threads.shutdown(wait=False, cancel_futures=True)
        self._preview_threads.shutdown(wait=False, cancel_futures=True)
        self._data_threads.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

