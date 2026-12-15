"""The preprocessing window.

It does for a project what the dashboard does (``behapy dashboard``),
through the workbench (``behapy.workbench``): the table of the
recordings with what each has for preprocessing, the raw trace of the
open recording with its rejected intervals, the marks of their steps
and its reference window edited by gestures in two modes and keys on a
selected interval (with undo),
the config of the
project and the settings of the recording, a preview of what
``Dataset.preprocess`` stores with the marks of a joint fit and its fit
record (what the derivative holds of the recording when it is opened,
or a preview made from the marks as they are; greyed out once it is not
what ``preprocess`` would store now), and preprocessing of many
recordings into a derivative.
Normalising, for the preview and for the batch, runs in worker processes
(``JobPool``), so the window never waits for a fit, and either can be
cancelled.
"""

from __future__ import annotations

import logging
from dataclasses import astuple

from PySide6 import QtCore, QtGui, QtWidgets

from behapy import fp
from behapy.dataset import RecordingId
from behapy.workbench import (
    PROGRESS,
    JobPool,
    JobState,
    Mode,
    ProjectSession,
    column_table,
    preprocess_recordings,
)
from behapy.workbench.panels import (
    FIT_MARKS,
    MARK_STYLES,
    MARKED_PANELS,
    TRACE_MARKS,
    joint_marks,
    panel_curves,
)

from .columns_dialog import ColumnsDialog
from .forms import ConfigForm, RecordingSettingsForm
from .theme import STALE_OPACITY, error_style, theme
from .trace import TraceView, channel_color
from .widgets import DictTree, FrameModel, LogPane, QtLogHandler

__all__ = ["MODE_HELP", "PreprocessWindow", "legend_html"]

logger = logging.getLogger(__name__)

# what changed since a result was stored, in words
_CHANGES = {"rejections": "rejected intervals", "config": "settings", "raw": "raw data"}

# The modes of the desktop app. The workbench has two more, those of the
# dashboard that mark a step; here a selected interval is marked by keys.
MODE_NAMES = {
    Mode.REJECT: "Reject",
    Mode.REFERENCE_WINDOW: "Reference window",
}
MODE_HELP = {
    Mode.REJECT: (
        "Shift + drag across the trace to reject that stretch. Click a rejected "
        "interval to select it, then press I to mark its step 'instrument' (a "
        "step of the light there, at any length of the interval, goes into both "
        "baselines and out of dF/F), K to mark it 'keep' (a change of the level "
        "across it stays in dF/F, as after an injection) or D to take the mark "
        "off (the kind of the config). Delete, or a double click, removes it."
    ),
    Mode.REFERENCE_WINDOW: (
        "Shift + drag across the trace to make that stretch the reference "
        "window: the joint fit takes its level as dF/F = 0. Clear it under "
        "Recording settings to let the fit choose. A click selects a rejected "
        "interval, and its keys work as in Reject."
    ),
}
# The keys on a selected interval: the mark each gives (None: no mark)
MARK_KEYS = {"I": "instrument", "K": "keep", "D": None}
_NAVIGATION = "Drag to pan, turn the wheel to zoom."
_STATUS_HEADERS = {
    "rejections": "rejections file",
    "n_rejected": "intervals",
    "settings": "settings",
    "problem": "problem",
    "stored": "stored",
    "methods": "methods",
}
# how often the window reads what the workers sent, in ms
POLL_MS = 100


def legend_html(groups, title: str, note: str = "") -> str:
    """Rich text that names the marks of ``groups``, each beside a swatch
    in its colour."""
    items = []
    for group in groups:
        style = MARK_STYLES[group]
        swatch = "&#9474;" if style["line"] else "&#9632;"
        items.append(
            f'<span style="color:{style["color"]}; font-weight:bold">{swatch}</span> '
            f'{style["label"]}{" (" + style["dash"] + ")" if style["line"] else ""}'
        )
    note = f' <span style="color:#888">{note}</span>' if note else ""
    return f"<b>{title}</b> " + " &nbsp; ".join(items) + note


class PreprocessWindow(QtWidgets.QMainWindow):
    """The preprocessing window of the desktop app.

    Args:
        root: The project folder to open, or None.
        preview_pool, batch_pool: The ``JobPool`` that normalises the
            previews and the one that preprocesses batches; None makes
            one of a worker each, which the window closes when it closes.

    Signals:
        projectOpened(str): A project was opened; its root.
        columnsChanged(): The columns of the recordings were saved.
    """

    projectOpened = QtCore.Signal(str)
    columnsChanged = QtCore.Signal()

    def __init__(self, root=None, *, preview_pool: JobPool | None = None,
                 batch_pool: JobPool | None = None):
        super().__init__()
        self.setWindowTitle("behapy: preprocessing")
        self.session: ProjectSession | None = None
        self.mode = Mode.REJECT
        self._own_pools = []
        if preview_pool is None:
            preview_pool = JobPool(1)
            self._own_pools.append(preview_pool)
        if batch_pool is None:
            batch_pool = JobPool(1)
            self._own_pools.append(batch_pool)
        self.preview_pool = preview_pool
        self.batch_pool = batch_pool
        self.preview_job = None
        self.batch_job = None
        self.preprocessed = None
        # the derivative that stores the result in the preview; None for
        # a preview made here
        self.stored_from = None
        # whether the preview is not what preprocess would store now
        self.preview_stale = False
        # counts the changes that a preview made earlier does not show
        self._version = 0
        self._preview_version = None
        self._stale_check = None
        self._log_seen: dict = {}
        self._selecting = False

        self._build()
        self.log_handler = QtLogHandler(logging.INFO)
        self.log_handler.emitter.record.connect(self.log.add)
        logging.getLogger("behapy").addHandler(self.log_handler)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(POLL_MS)
        self._status_timer = QtCore.QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self.refresh_status)

        self.resize(1500, 950)
        # the plots follow the light or dark mode of the app
        theme().watch(self)
        if root is not None:
            self.open_project(root)

    # ------------------------------------------------------------------
    # Building

    def _build(self) -> None:
        # the actions
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("main toolbar")
        self.open_action = toolbar.addAction("Open project…", self._choose_project)
        self.open_action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        toolbar.addSeparator()
        self.undo_action = toolbar.addAction("Undo", self.undo)
        self.undo_action.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self.redo_action = toolbar.addAction("Redo", self.redo)
        self.redo_action.setShortcuts(
            [QtGui.QKeySequence.StandardKey.Redo, QtGui.QKeySequence("Ctrl+Y")]
        )
        toolbar.addSeparator()
        toolbar.addWidget(QtWidgets.QLabel(" Shift + drag on the trace: "))
        self.mode_group = QtGui.QActionGroup(self)
        self.mode_actions = {}
        for n, (mode, name) in enumerate(MODE_NAMES.items(), start=1):
            action = toolbar.addAction(name)
            action.setCheckable(True)
            action.setShortcut(QtGui.QKeySequence(f"Ctrl+{n}"))
            action.triggered.connect(lambda checked=False, mode=mode: self.set_mode(mode))
            self.mode_group.addAction(action)
            self.mode_actions[mode] = action
        self.mode_actions[Mode.REJECT].setChecked(True)
        toolbar.addSeparator()
        self.full_rate = QtWidgets.QCheckBox("Full rate")
        self.full_rate.setToolTip("Draw the raw recording as recorded, not downsampled")
        self.full_rate.toggled.connect(lambda _: self.draw_trace())
        toolbar.addWidget(self.full_rate)
        self.fit_y = QtWidgets.QCheckBox("Fit y to view")
        self.fit_y.setChecked(True)
        self.fit_y.toggled.connect(self._set_fit_y)
        toolbar.addWidget(self.fit_y)
        toolbar.addAction("Show all", lambda: self.trace.show_all())

        # the left side: tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._recordings_tab(), "Recordings")
        self.settings_form = RecordingSettingsForm()
        self.settings_form.startEdited.connect(self._start_typed)
        self.settings_form.windowEdited.connect(self._window_typed)
        self.tabs.addTab(self.settings_form, "Recording settings")
        self.config_form = ConfigForm()
        self.config_form.saved.connect(self._config_saved)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.config_form)
        self.tabs.addTab(scroll, "Project config")
        self.fit_tree = DictTree()
        self.tabs.addTab(self.fit_tree, "Fit record")

        # the right side: the trace over the preview
        self.mode_help = QtWidgets.QLabel()
        self.mode_help.setWordWrap(True)
        self.trace_legend = QtWidgets.QLabel(
            legend_html(TRACE_MARKS, "On the trace:", "Where bands overlap, their colours mix.")
        )
        self.trace_legend.setWordWrap(True)
        self.recording_label = QtWidgets.QLabel("No recording is open.")
        self.trace = TraceView()
        self.trace.boxSelected.connect(self.box_select)
        self.trace.clicked.connect(self.click)
        self.trace.doubleTapped.connect(self.double_tap)
        # the keys on the selected interval, while the trace has the focus
        self.mark_shortcuts = {}
        for key, kind in MARK_KEYS.items():
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self.trace)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda kind=kind: self.mark_selected(kind))
            self.mark_shortcuts[key] = shortcut
        self.delete_shortcuts = []
        for key in (QtGui.QKeySequence.StandardKey.Delete, QtGui.QKeySequence("Backspace")):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self.trace)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(self.remove_selected)
            self.delete_shortcuts.append(shortcut)
        self.selected = None
        top = QtWidgets.QWidget()
        top_layout = QtWidgets.QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self.recording_label)
        top_layout.addWidget(self.mode_help)
        top_layout.addWidget(self.trace_legend)
        top_layout.addWidget(self.trace, 1)

        self.preview_button = QtWidgets.QPushButton("Update preview")
        self.preview_button.setToolTip(
            "Normalise the recording as preprocess would store it, in a worker process"
        )
        self.preview_button.clicked.connect(self.update_preview)
        self.cancel_preview_button = QtWidgets.QPushButton("Cancel")
        self.cancel_preview_button.clicked.connect(self.cancel_preview)
        self.cancel_preview_button.setEnabled(False)
        self.preview_state = QtWidgets.QLabel("")
        self.preview_state.setWordWrap(True)
        self.fit_legend = QtWidgets.QLabel(
            legend_html(
                FIT_MARKS, "On the panels of a joint fit:",
                "Rejected samples are gaps in the curves; dashed curves are the "
                "fitted baselines and the low-pass filter.",
            )
        )
        self.fit_legend.setWordWrap(True)
        self.preview = TraceView(gestures=False)
        bottom = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.preview_button)
        row.addWidget(self.cancel_preview_button)
        row.addWidget(self.preview_state, 1)
        bottom_layout.addLayout(row)
        bottom_layout.addWidget(self.fit_legend)
        bottom_layout.addWidget(self.preview, 1)

        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        right.addWidget(top)
        right.addWidget(bottom)
        right.setStretchFactor(0, 2)
        right.setStretchFactor(1, 3)
        main = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        main.addWidget(self.tabs)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        main.setSizes([480, 1020])
        self.setCentralWidget(main)

        # the log
        self.log = LogPane()
        dock = QtWidgets.QDockWidget("Log", self)
        dock.setObjectName("log")
        dock.setWidget(self.log)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.set_mode(Mode.REJECT)
        self._update_actions()

    def _recordings_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        self.project_label = QtWidgets.QLabel("No project is open.")
        self.project_label.setWordWrap(True)
        layout.addWidget(self.project_label)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Derivative"))
        self.derivative = QtWidgets.QComboBox()
        self.derivative.setEditable(True)
        self.derivative.setToolTip(
            "The derivative whose stored results the table shows, and into which "
            "the recordings are preprocessed"
        )
        self.derivative.lineEdit().editingFinished.connect(self._derivative_changed)
        self.derivative.activated.connect(lambda _: self._derivative_changed())
        row.addWidget(self.derivative, 1)
        layout.addLayout(row)

        self.status_model = FrameModel(headers=_STATUS_HEADERS)
        self.table = QtWidgets.QTableView()
        self.table.setModel(self.status_model)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.selectionModel().currentRowChanged.connect(self._row_changed)
        layout.addWidget(self.table, 1)

        buttons = QtWidgets.QHBoxLayout()
        self.find_button = QtWidgets.QPushButton("Find disconnects")
        self.find_button.clicked.connect(lambda: self._edit("find_disconnects"))
        self.bounds_button = QtWidgets.QPushButton("Add event-bound rejects")
        self.bounds_button.clicked.connect(lambda: self._edit("add_event_bounds"))
        self.clear_button = QtWidgets.QPushButton("Reset rejects")
        self.clear_button.clicked.connect(lambda: self._edit("clear_rejections"))
        self.columns_button = QtWidgets.QPushButton("Columns of the recordings…")
        self.columns_button.setToolTip(
            "Values that the names of the recordings decide, such as the region of a label "
            "or the condition of a subject, for the levels of the templates; kept in "
            "etc/columns.json"
        )
        self.columns_button.clicked.connect(lambda: self.edit_columns())
        for b in (self.find_button, self.bounds_button, self.clear_button, self.columns_button):
            buttons.addWidget(b)
        layout.addLayout(buttons)
        self.columns_message = QtWidgets.QLabel("")
        self.columns_message.setWordWrap(True)
        self.columns_message.setVisible(False)
        layout.addWidget(self.columns_message)

        box = QtWidgets.QGroupBox("Preprocess into the derivative")
        box_layout = QtWidgets.QVBoxLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.overwrite = QtWidgets.QCheckBox("Overwrite stored results")
        row.addWidget(self.overwrite)
        row.addStretch(1)
        box_layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.batch_selected_button = QtWidgets.QPushButton("Preprocess selected")
        self.batch_selected_button.clicked.connect(lambda: self.start_batch(selected=True))
        self.batch_all_button = QtWidgets.QPushButton("Preprocess all")
        self.batch_all_button.clicked.connect(lambda: self.start_batch(selected=False))
        self.cancel_batch_button = QtWidgets.QPushButton("Cancel")
        self.cancel_batch_button.clicked.connect(self.cancel_batch)
        for b in (self.batch_selected_button, self.batch_all_button, self.cancel_batch_button):
            row.addWidget(b)
        box_layout.addLayout(row)
        self.batch_progress = QtWidgets.QProgressBar()
        self.batch_progress.setFormat("%v of %m")
        self.batch_progress.setValue(0)
        self.batch_progress.setTextVisible(False)
        box_layout.addWidget(self.batch_progress)
        self.batch_state = QtWidgets.QLabel("")
        self.batch_state.setWordWrap(True)
        box_layout.addWidget(self.batch_state)
        layout.addWidget(box)
        return tab

    # ------------------------------------------------------------------
    # The project

    @property
    def editor(self):
        """The ``RecordingEditor`` of the open recording, or None."""
        return None if self.session is None else self.session.editor

    def _choose_project(self) -> None:
        root = QtWidgets.QFileDialog.getExistingDirectory(self, "Open a behapy project")
        if root:
            self.open_project(root)

    def open_project(self, root) -> None:
        """Open a project folder: its recordings, its config and its
        derivatives."""
        self.cancel_preview()
        self.session = ProjectSession(root)
        self._set_preview(None)
        self.project_label.setText(str(self.session.dataset.root))
        self.setWindowTitle(f"behapy: preprocessing {self.session.dataset.root}")
        self.config_form.show_project(self.session.dataset)
        self.derivative.blockSignals(True)
        self.derivative.clear()
        names = self.session.dataset.derivatives()
        default = self.session.default_derivative()
        if default is not None and default not in names:
            names = [default, *names]
        self.derivative.addItems(names)
        if default is not None:
            self.derivative.setCurrentText(default)
        self.derivative.blockSignals(False)
        self._show_recording()
        self.refresh_status()
        logger.info(f"Opened the project {self.session.dataset.root}.")
        self.projectOpened.emit(str(self.session.dataset.root))

    def derivative_name(self) -> str | None:
        """The derivative named in the box, or None."""
        name = self.derivative.currentText().strip()
        return name or None

    def refresh_status(self) -> None:
        """Read the table of the recordings again."""
        if self.session is None:
            return
        name = self.derivative_name()
        try:
            status = self.session.status(name)
        except ValueError as e:
            self.batch_state.setText(f"The derivative {name!r}: {e}")
            self.batch_state.setStyleSheet(error_style())
            status = self.session.status(None)
        current = self.session.recording
        # the columns of the recordings, after what they have for
        # preprocessing
        columns = self.columns()
        if columns:
            status = status.join(column_table(status.index, columns))
        self._selecting = True
        try:
            self.status_model.set_frame(status)
            self.table.resizeColumnsToContents()
            if current is not None:
                row = self.status_model.row_of(astuple(current))
                if row is not None:
                    self.table.selectRow(row)
        finally:
            self._selecting = False

    def columns(self) -> list:
        """The columns of the recordings of the project; [] when its file
        does not load, which is said under the table."""
        if self.session is None:
            return []
        try:
            columns = self.session.dataset.load_columns()
        except ValueError as e:
            self.columns_message.setText(str(e))
            self.columns_message.setStyleSheet(error_style())
            self.columns_message.setVisible(True)
            return []
        self.columns_message.setVisible(False)
        return columns

    def edit_columns(self, dialog: ColumnsDialog | None = None) -> bool:
        """Edit the columns of the recordings in a dialog, and save them
        in the project when it is accepted.

        Args:
            dialog: The dialog, for the tests; None makes one and shows it
                until it is closed.

        Returns:
            Whether the columns were saved.
        """
        if self.session is None:
            return False
        if dialog is None:
            dialog = ColumnsDialog(self.columns(), self.session.status(None).index, self)
            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return False
        columns = dialog.columns()
        self.session.dataset.save_columns(columns)
        logger.info(
            f"Saved {len(columns)} columns of the recordings"
            + (f": {', '.join(c.name for c in columns)}." if columns else ".")
        )
        self.refresh_status()
        self.columnsChanged.emit()
        return True

    def _derivative_changed(self) -> None:
        self.refresh_status()
        # what the derivative stores of the open recording, unless a
        # preview made here is up to date
        if self.stored_from != self._stored_name() and not self._made_here_and_current():
            self.show_stored()

    def _schedule_status(self) -> None:
        self._status_timer.start(300)

    # ------------------------------------------------------------------
    # The open recording

    def _row_changed(self, current, previous) -> None:
        if self._selecting or not current.isValid():
            return
        self.open_recording(RecordingId(*self.status_model.key(current.row())))

    def open_recording(self, rec: RecordingId) -> bool:
        """Open a recording: its trace, its marks and its settings.

        Returns:
            Whether it opened; when it does not, the error is shown and
            logged, and the recording that was open stays open.
        """
        if self.session is None:
            return False
        self.cancel_preview()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.session.open(rec)
        except Exception as e:
            logger.error(f"{rec} does not open: {type(e).__name__}: {e}")
            QtWidgets.QMessageBox.warning(self, "The recording does not open", str(e))
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._version += 1
        self.selected = None
        self._set_preview(*self._load_stored())
        self._show_recording()
        self._schedule_status()
        return True

    def _show_recording(self) -> None:
        editor = self.editor
        if editor is None:
            self.recording_label.setText("No recording is open.")
        else:
            self.recording_label.setText(f"<b>{editor.recording}</b>")
        self.draw_trace()
        self._show_settings()
        self._draw_preview()
        self._update_actions()

    def draw_trace(self) -> None:
        """Draw the channels of the open recording, each in a plot."""
        self.trace.clear()
        editor = self.editor
        if editor is None:
            return
        raw = editor.raw if self.full_rate.isChecked() else editor.trace
        time = fp.index_seconds(raw.data.index)
        for channel in raw.data.columns:
            row = self.trace.add_plot(f"{channel} ({raw.types.get(channel)})")
            self.trace.add_curve(
                row, channel, time, raw.data[channel].to_numpy(), channel_color(channel)
            )
        self.trace.set_fit_y(self.fit_y.isChecked())
        self.trace.show_all()
        self.draw_marks()
        self.trace.link_x(self.preview)

    def draw_marks(self) -> None:
        """Draw the rejected intervals with their marks, the start that the
        config rejects, the reference window and the selected interval on
        the trace."""
        editor = self.editor
        if editor is None or not self.trace.plots:
            return
        marks = editor.marks
        kinds = marks.kinds()
        # the selection follows its interval as it is marked, merged or undone
        if self.selected is not None and self.selected not in kinds:
            self.selected = self._interval_at(sum(self.selected) / 2)
        self.trace.set_selection(self.selected)
        self.trace.set_marks("Rejected", [iv for iv, kind in kinds.items() if kind is None])
        self.trace.set_marks("Instrument", [iv for iv, kind in kinds.items() if kind == "instrument"])
        self.trace.set_marks("Keep", [iv for iv, kind in kinds.items() if kind == "keep"])
        start = editor.start_interval()
        self.trace.set_marks("Start", [] if start is None else [(start.begin, start.end)])
        self.trace.set_marks(
            "Window", [] if marks.reference_window is None else [marks.reference_window]
        )

    def _show_settings(self) -> None:
        editor = self.editor
        if editor is None:
            self.settings_form.show_recording(None, {}, None)
            return
        try:
            effective = editor.config().to_dict()
        except ValueError:
            effective = None
        self.settings_form.show_recording(
            editor.marks, editor.settings, effective, editor.settings_problem
        )

    def _set_fit_y(self, on: bool) -> None:
        self.trace.set_fit_y(on)
        self.preview.set_fit_y(on)

    # ------------------------------------------------------------------
    # Edits

    def set_mode(self, mode: Mode) -> None:
        """What Shift + drag and a double click on the trace do."""
        self.mode = Mode(mode)
        self.mode_actions[self.mode].setChecked(True)
        self.mode_help.setText(f"{MODE_HELP[self.mode]} {_NAVIGATION}")

    def _edit(self, method: str, *args) -> bool:
        """Call an edit of the editor; show what it changed or why not."""
        editor = self.editor
        if editor is None:
            return False
        try:
            changed = getattr(editor, method)(*args)
        except ValueError as e:
            self._show_settings()
            self.settings_form.set_message(f"{e} Nothing was written.")
            logger.error(f"{editor.recording}: {e}")
            return False
        if changed:
            self._edited()
        return changed

    def _edited(self) -> None:
        self._version += 1
        self.draw_marks()
        self._show_settings()
        self._update_actions()
        self._update_preview_state()
        self._schedule_status()

    def box_select(self, start: float, end: float) -> bool:
        """A Shift + drag on the trace from ``start`` to ``end`` s. In
        Reject mode the interval that holds it is then selected."""
        changed = self._edit("box_select", start, end, self.mode)
        if self.mode is Mode.REJECT and self.editor is not None:
            self.selected = self._interval_at((float(start) + float(end)) / 2)
            self.trace.set_selection(self.selected)
        return changed

    def double_tap(self, time: float) -> bool:
        """A double click on the trace at ``time`` s."""
        return self._edit("double_tap", time, self.mode)

    def _interval_at(self, time: float):
        """``(start, end)`` of the rejected interval that holds ``time`` s, or None."""
        editor = self.editor
        if editor is None:
            return None
        held = [iv for iv in editor.marks.kinds() if iv[0] <= time <= iv[1]]
        return held[0] if held else None

    def click(self, time: float) -> None:
        """A click on the trace at ``time`` s: it selects the rejected
        interval under it, or nothing."""
        self.selected = self._interval_at(float(time))
        self.trace.set_selection(self.selected)

    def mark_selected(self, kind) -> bool:
        """Mark the step of the selected interval: ``"instrument"``,
        ``"keep"``, or None for no mark (the kind of the config)."""
        if self.selected is None:
            return False
        return self._edit("mark", sum(self.selected) / 2, kind)

    def remove_selected(self) -> bool:
        """Remove the selected interval: its stretch is kept again."""
        if self.selected is None:
            return False
        time, self.selected = sum(self.selected) / 2, None
        removed = self._edit("remove_rejection", time)
        self.trace.set_selection(None)
        return removed

    def undo(self) -> bool:
        return self._edit("undo")

    def redo(self) -> bool:
        return self._edit("redo")

    def _window_typed(self, window) -> None:
        if window is None:
            self._edit("clear_reference_window")
        else:
            self._edit("set_reference_window", *window)

    def _start_typed(self, start_s) -> None:
        editor = self.editor
        if editor is None:
            return
        try:
            if start_s is None:
                editor.update_settings(remove="reject_start_s")
            else:
                editor.update_settings({"reject_start_s": start_s})
        except ValueError as e:
            self._show_settings()
            self.settings_form.set_message(f"{e} Nothing was written.")
            logger.error(f"{editor.recording}: {e}")
            return
        self._edited()

    def _config_saved(self) -> None:
        self._version += 1
        editor = self.editor
        try:
            if editor is not None and editor.refresh_trace():
                self.draw_trace()
        except Exception as e:
            # the config takes any whole number as the factor
            self.config_form.error.setText(
                f"The trace cannot be downsampled with this config: {type(e).__name__}: {e}"
            )
            self.config_form.error.show()
            logger.error(f"{editor.recording}: the trace cannot be downsampled: {e}")
        # the start that the config rejects may have changed
        self.draw_marks()
        self._show_settings()
        self._update_preview_state()
        self._schedule_status()

    def _update_actions(self) -> None:
        editor = self.editor
        open_ = editor is not None
        self.undo_action.setEnabled(open_ and editor.can_undo)
        self.redo_action.setEnabled(open_ and editor.can_redo)
        for b in (self.find_button, self.bounds_button, self.clear_button, self.preview_button):
            b.setEnabled(open_)
        running = self.batch_job is not None and not self.batch_job.finished
        self.batch_selected_button.setEnabled(self.session is not None and not running)
        self.batch_all_button.setEnabled(self.session is not None and not running)
        self.cancel_batch_button.setEnabled(running)

    # ------------------------------------------------------------------
    # The preview

    def update_preview(self) -> None:
        """Normalise the open recording in a worker, as ``preprocess``
        would store it with the marks as they are now."""
        editor = self.editor
        if editor is None:
            return
        self.cancel_preview()
        job = self.preview_pool.submit(
            editor.dataset.normalise, editor.recording, intervals=editor.intervals
        )
        job.label = f"preview of {editor.recording}"
        self.preview_job = (job, editor.recording, self._version)
        self.cancel_preview_button.setEnabled(True)
        self.preview_state.setStyleSheet("")
        self.preview_state.setText("Normalising in a worker process…")

    def cancel_preview(self) -> None:
        """Stop the preview that is being made, if any."""
        if self.preview_job is not None:
            job = self.preview_job[0]
            if not job.finished:
                self.preview_pool.cancel(job)
                self.preview_state.setText("The preview was cancelled.")
            self.preview_job = None
        self.cancel_preview_button.setEnabled(False)

    def _preview_done(self, job, rec, version) -> None:
        self.preview_job = None
        self.cancel_preview_button.setEnabled(False)
        editor = self.editor
        if editor is None or editor.recording != rec:
            return
        if job.state is JobState.FAILED:
            self.preview_state.setStyleSheet(error_style())
            self.preview_state.setText(f"The recording does not normalise: {job.error}")
            logger.error(f"The preview of {rec}: {job.error}")
            return
        self._set_preview(job.result, version=version)
        if editor.refresh_trace():
            self.draw_trace()
        self._draw_preview()

    def _set_preview(self, pre, stored_from: str | None = None, version: int | None = None) -> None:
        """What the preview shows: a result stored in the derivative
        ``stored_from``, or one made here from the marks of ``version``."""
        self.preprocessed = pre
        self.stored_from = stored_from if pre is not None else None
        self._preview_version = version
        self._stale_check = None

    def _stored_name(self) -> str | None:
        """The derivative in the box, or the default one; None for none."""
        if self.session is None:
            return None
        return self.derivative_name() or self.session.default_derivative()

    def _load_stored(self) -> tuple:
        """What the derivative in the box stores of the open recording,
        and that derivative; (None, None) when it stores nothing."""
        editor = self.editor
        name = self._stored_name()
        if editor is None or name is None:
            return None, None
        try:
            return self.session.dataset.load_preprocessed(editor.recording, name), name
        except FileNotFoundError:
            return None, None
        except Exception as e:
            logger.warning(
                f"What {name} stores of {editor.recording} does not load: {type(e).__name__}: {e}"
            )
            return None, None

    def show_stored(self) -> bool:
        """Show in the preview what the derivative in the box stores of the
        open recording.

        Returns:
            Whether it stores the recording; the preview is empty when it
            does not.
        """
        self._set_preview(*self._load_stored())
        self._draw_preview()
        return self.preprocessed is not None

    def _made_here_and_current(self) -> bool:
        return (
            self.preprocessed is not None
            and self.stored_from is None
            and self._preview_version == self._version
        )

    def _stored_may_have_changed(self) -> None:
        """After a batch: show what the derivative stores now, unless a
        preview made here is up to date."""
        if self.editor is not None and not self._made_here_and_current():
            self.show_stored()

    def _stored_changes(self) -> list:
        """What changed since the result in the preview was stored
        (``Dataset.preprocessed_is_stale``), read once per edit."""
        key = (self._version, self.stored_from)
        if self._stale_check is None or self._stale_check[0] != key:
            try:
                changes = self.session.dataset.preprocessed_is_stale(
                    self.editor.recording, self.stored_from
                )
            except Exception as e:
                # a config that does not load now, for one
                logger.warning(
                    f"{self.editor.recording}: what {self.stored_from} stores cannot be "
                    f"compared with the marks and the settings now: {type(e).__name__}: {e}"
                )
                changes = ["config"]
            self._stale_check = (key, changes)
        return self._stale_check[1]

    def _update_preview_state(self) -> None:
        """Say whether the preview is what preprocess would store now, and
        grey it out when it is not."""
        if self.preprocessed is None or self.editor is None:
            self.preview_stale = False
            return
        if self.stored_from is not None:
            changes = self._stored_changes()
            stale = bool(changes)
            if stale:
                what = " and the ".join(_CHANGES.get(c, c) for c in changes)
                text = (
                    f"Stored in {self.stored_from}; the {what} changed since: preprocess "
                    "it again, or update the preview."
                )
            else:
                text = f"Stored in {self.stored_from}, with the marks and the settings as they are now."
        else:
            stale = self._preview_version != self._version
            text = (
                "The marks or the settings changed since: update the preview."
                if stale
                else "The preview is what preprocess would store now."
            )
        self.preview_stale = stale
        for plot in self.preview.plots:
            plot.setOpacity(STALE_OPACITY if stale else 1.0)
        if self.preview_job is None:
            self.preview_state.setStyleSheet(error_style(warning=True) if stale else "")
            self.preview_state.setText(text)

    def _draw_preview(self) -> None:
        """Draw the panels of ``preprocessed``, the marks of a joint fit
        and its fit record."""
        self.preview.clear()
        self.fit_tree.clear()
        pre = self.preprocessed
        if pre is None:
            self.preview_stale = False
            if self.preview_job is None:
                self.preview_state.setStyleSheet("")
                self.preview_state.setText(
                    "" if self.editor is None else "Update the preview to see the recording normalised."
                )
            self.settings_form.set_automatic("")
            return
        for panel, curves in panel_curves(pre):
            row = self.preview.add_plot(panel.label, legend=True)
            for curve in curves:
                self.preview.add_curve(
                    row, (panel.name, curve.signal, curve.quantity), curve.time, curve.values,
                    channel_color(curve.channel), dashed=curve.dashed, name=curve.label,
                )
            if panel.name in MARKED_PANELS:
                marks = [joint_marks(pre.fits.get(s, {})) for s in pre.signals]
                marks = [m for m in marks if m is not None]
                if marks:
                    self.preview.set_marks(
                        "Reference", [m["reference"] for m in marks if m["reference"]], [row]
                    )
                    self.preview.set_marks(
                        "Transitions", [t for m in marks for t in m["transitions"]], [row]
                    )
                    self.preview.set_marks(
                        "Instrument_steps", [t for m in marks for t in m["instrument_steps"]], [row]
                    )
                    self.preview.set_marks(
                        "Gap_steps", [t for m in marks for t in m["gap_steps"]], [row]
                    )
                    self.preview.set_marks(
                        "Large_steps", [t for m in marks for t in m["large_steps"]], [row]
                    )
        self.preview.set_fit_y(self.fit_y.isChecked())
        self.trace.link_x(self.preview)
        rng = self.trace.x_range()
        if rng is not None:
            self.preview.set_x_range(*rng)
        for signal in pre.signals:
            self.fit_tree.add_root(signal, pre.fits.get(signal, {}), expand=2)
        self.settings_form.set_automatic(self._automatic_text(pre))
        self._update_preview_state()

    def _automatic_text(self, pre) -> str:
        editor = self.editor
        own = editor is not None and editor.marks.reference_window is not None
        lines = []
        for signal in pre.signals:
            marks = joint_marks(pre.fits.get(signal, {}))
            if marks is None or marks["reference"] is None:
                continue
            start, end = marks["reference"]
            how = "the window of this recording" if own else "chosen automatically"
            lines.append(f"{signal}: reference {start:.1f} to {end:.1f} s ({how})")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # The batch

    def start_batch(self, selected: bool = False) -> None:
        """Preprocess the selected recordings, or all, into the derivative
        in the box, in a worker."""
        if self.session is None or (self.batch_job is not None and not self.batch_job.finished):
            return
        if selected:
            rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
            recordings = [RecordingId(*self.status_model.key(r)) for r in rows]
            if not recordings:
                self._batch_message("Select the recordings to preprocess in the table.", error=True)
                return
        else:
            recordings = None
        name = self.derivative_name()
        if name is None and self.session.default_derivative() is None:
            self._batch_message(
                "Name the derivative to preprocess into: the project has no default.", error=True
            )
            return
        self.batch_job = self.batch_pool.submit(
            preprocess_recordings, self.session.dataset, recordings, name,
            self.overwrite.isChecked(), progress=PROGRESS,
        )
        total = len(recordings) if recordings is not None else len(self.status_model.frame())
        self.batch_job.label = f"preprocess into {name or 'the default derivative'}"
        self.batch_progress.setRange(0, max(total, 1))
        self.batch_progress.setValue(0)
        self.batch_progress.setTextVisible(True)
        self._batch_message(f"Preprocessing {total} recordings…")
        self._update_actions()

    def cancel_batch(self) -> None:
        """Stop the batch; what it wrote stays."""
        job = self.batch_job
        if job is not None and not job.finished:
            self.batch_pool.cancel(job)
            done = job.progress[0] if job.progress else 0
            self._batch_message(
                f"Cancelled after {done} recordings; what was written stays.", error=True
            )
            self._stored_may_have_changed()
            self._update_actions()
            self._schedule_status()

    def _batch_message(self, text: str, error: bool = False) -> None:
        self.batch_state.setStyleSheet(error_style() if error else "")
        self.batch_state.setText(text)

    def _batch_changed(self, job) -> None:
        if job.progress:
            done, total, rec = job.progress
            self.batch_progress.setRange(0, max(total, 1))
            self.batch_progress.setValue(done)
            self._batch_message(f"{done} of {total}: {rec}")
        if job.state is JobState.DONE:
            result = job.result
            self._batch_message(f"{result.derivative}: {result}", error=bool(result.errors))
            if self.derivative.findText(result.derivative) < 0:
                self.derivative.addItem(result.derivative)
            if self.derivative_name() != result.derivative:
                self.derivative.setCurrentText(result.derivative)
            self.refresh_status()
            self._stored_may_have_changed()
        elif job.state is JobState.FAILED:
            self._batch_message(f"The batch failed: {job.error}", error=True)
            self.refresh_status()
            self._stored_may_have_changed()
        self._update_actions()

    # ------------------------------------------------------------------
    # The workers

    def poll(self) -> list:
        """Read what the workers sent: progress, log records and results."""
        changed = []
        for pool in {id(p): p for p in (self.preview_pool, self.batch_pool)}.values():
            changed.extend(pool.poll(0))
        for job in changed:
            seen = self._log_seen.get(job.id, 0)
            for entry in job.logs[seen:]:
                self.log.add(entry.level, entry.logger, entry.message, entry.created, job.label)
            self._log_seen[job.id] = len(job.logs)
            if self.preview_job is not None and job is self.preview_job[0] and job.finished:
                self._preview_done(*self.preview_job)
            elif job is self.batch_job:
                self._batch_changed(job)
        return changed

    def wait_for(self, job, timeout: float = 60.0) -> None:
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
        for pool in self._own_pools:
            pool.close()
        super().closeEvent(event)
