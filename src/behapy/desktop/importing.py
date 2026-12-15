"""The Import tab of the desktop app: instrument data into ``rawdata/``
of a project, with an import profile, in four steps.

1. **Source**: the format, the folder of the sources and a scan of their
   headers.
2. **Stores**: a table of the stores the scan found, each given a role
   in place (a channel of a recording, an events file, or none).
3. **Names**: everything the scan found in each source, one column per
   value; a click on a value shows its parts, and a click on a part puts
   it in the template of a name (``{path.2}``, ``{Subject.1}``). The
   names each source gets are listed below, and can be typed in by hand
   for what the files and paths do not hold.
4. **Plan and import**: each row with its status and problems, a preview
   of the channels of a recording, and the import.

The window is a client of ``behapy.workbench.ImportSession``. Every
change of the profile is written at once, with undo and redo; the scan,
the preview and the import run in a ``JobPool``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import Dataset
from behapy.importers import NAME_FIELDS, STATUSES, STREAM_TYPES, importer, relative_root
from behapy.workbench import ImportSession, JobPool, JobState
from behapy.workbench.imports import ROLES, formats

from .theme import colors, error_style, theme
from .trace import TraceView, channel_color
from .widgets import FrameModel, LogPane, QtLogHandler, cell_text

__all__ = ["ChoiceDelegate", "EditableModel", "ImportWindow", "fit_columns"]

logger = logging.getLogger(__name__)

# How often the window reads what the workers sent, in ms
POLL_MS = 100
# The steps, in order
STEPS = ("Source", "Stores", "Names", "Plan and import")
# The columns of the plan that the table shows, in order
PLAN_SHOWN = ("source", "box", "store", "subject", "session", "task", "run", "label",
              "channel", "type", "reference", "events", "status", "problem")
# The columns of the plan that can be edited by hand
EDITABLE = NAME_FIELDS + ("label", "channel", "type", "reference", "events")
# The columns of the table of the stores, and those a role edits
STORE_SHOWN = ("store", "kind", "fs", "channels", "sources", "role", "box", "channel", "label",
               "reference", "store_channel", "events", "decode", "names", "invert")
STREAM_COLUMNS = ("box", "channel", "label", "reference", "store_channel")
EVENT_COLUMNS = ("box", "events", "decode", "names", "invert")
STORE_HEADERS = {"store_channel": "store channel", "fs": "rate (Hz)"}
# What the role column shows for no role
NO_ROLE = "leave out"
# The most files the question before an overwrite lists
_LISTED = 15
# The widest a column is made to fit its text, in px
_WIDEST = 320
# The rows whose text the width of a column is fitted to
_FITTED_ROWS = 200

_HINTS = {
    "Source": "Choose the format and the folder of the sources (the instrument storage, or a "
              "folder of the project), then scan them: only their headers are read.",
    "Stores": "Give each store a role: a type of channel (with the channel, the label of the "
              "recording site, and its reference), or events. A store of one box of a rig "
              "gets its box (A, B, ...). A change is taken when you leave the cell.",
    "Names": "Click a value to see its parts, then click a part to put it in the name you are "
             "editing. Below are the names each source gets; click one to type it in by hand "
             "(empty takes it back).",
    "Plan and import": "One row per channel and events file. Double-click a name, a label, a "
                       "channel, a type, a reference or an events file to change it; "
                       "right-click to leave rows or sources out. * marks a change by hand.",
}


class EditableModel(QtCore.QAbstractTableModel):
    """A DataFrame as a table whose cells can be edited where ``editable``
    says so. An edit calls ``commit(row, column, value)``, which returns
    ``""`` or why the value was not taken.

    Args:
        commit: The function that takes an edit.
        headers: Column name to the header shown, for those to rename.
        editors: Whether the view keeps an editor open on each cell that
            can be edited; the cell then shows no text of its own, which
            the editor shows.

    Signals:
        refused(str): An edit was not taken; why.
    """

    refused = QtCore.Signal(str)

    def __init__(self, commit=None, headers: dict | None = None, editors: bool = False,
                 parent=None):
        super().__init__(parent)
        self.commit = commit
        self.editors = editors
        self._headers = dict(headers or {})
        self._frame = pd.DataFrame()
        self._editable = lambda row, column: False
        self._marks: dict = {}

    def set_frame(self, frame: pd.DataFrame | None, editable=None,
                  marks: dict | None = None) -> bool:
        """Show a frame (with a plain index). A frame of the same rows
        and columns changes the cells in place, so that the selection,
        the open editors and the widths of the columns stay.

        Args:
            editable: ``(row, column) -> bool``, or None for none.
            marks: ``(row, column)`` to ``("error" | "edited" | "off",
                tooltip)``: an error is red, a cell edited by hand
                italic, a cell that does not apply grey.

        Returns:
            Whether the rows or the columns changed (the model was reset).
        """
        frame = pd.DataFrame() if frame is None else frame.reset_index(drop=True)
        same = (len(frame) == len(self._frame) and len(frame) > 0
                and list(frame.columns) == list(self._frame.columns))
        if same:
            self._frame = frame
            self._editable = editable or (lambda row, column: False)
            self._marks = dict(marks or {})
            self.dataChanged.emit(self.index(0, 0),
                                  self.index(len(frame) - 1, len(frame.columns) - 1))
            return False
        self.beginResetModel()
        self._frame = frame
        self._editable = editable or (lambda row, column: False)
        self._marks = dict(marks or {})
        self.endResetModel()
        return True

    def frame(self) -> pd.DataFrame:
        return self._frame

    def column_of(self, name: str) -> int:
        return list(self._frame.columns).index(name)

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self._frame)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self._frame.columns)

    def _value(self, index):
        return self._frame.iat[index.row(), index.column()]

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        value = self._value(index)
        column = self._frame.columns[index.column()]
        mark = self._marks.get((index.row(), column))
        if isinstance(value, (bool, np.bool_)):
            if role == QtCore.Qt.ItemDataRole.CheckStateRole and self._editable(index.row(), column):
                return (QtCore.Qt.CheckState.Checked if value
                        else QtCore.Qt.CheckState.Unchecked)
            if role == QtCore.Qt.ItemDataRole.DisplayRole:
                return "" if self._editable(index.row(), column) else cell_text(value)
            return None
        if role in (QtCore.Qt.ItemDataRole.DisplayRole, QtCore.Qt.ItemDataRole.EditRole):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return ""
            if (role == QtCore.Qt.ItemDataRole.DisplayRole and self.editors
                    and self._editable(index.row(), column)):
                return ""
            text = cell_text(value)
            if role == QtCore.Qt.ItemDataRole.DisplayRole and column == "role" and not text:
                return NO_ROLE
            return text
        if role == QtCore.Qt.ItemDataRole.ToolTipRole and mark is not None:
            return mark[1]
        if role == QtCore.Qt.ItemDataRole.ForegroundRole and mark is not None:
            if mark[0] == "error":
                return QtGui.QColor(colors().error)
            if mark[0] == "off":
                return QtGui.QColor(QtWidgets.QApplication.palette().color(
                    QtGui.QPalette.ColorRole.PlaceholderText))
        if role == QtCore.Qt.ItemDataRole.FontRole and mark is not None and mark[0] == "edited":
            font = QtGui.QFont()
            font.setItalic(True)
            return font
        return None

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid() and self._editable(index.row(), self._frame.columns[index.column()]):
            if isinstance(self._value(index), (bool, np.bool_)):
                flags |= QtCore.Qt.ItemFlag.ItemIsUserCheckable
            else:
                flags |= QtCore.Qt.ItemFlag.ItemIsEditable
        return flags

    def setData(self, index, value, role=QtCore.Qt.ItemDataRole.EditRole):
        if not index.isValid() or self.commit is None:
            return False
        column = self._frame.columns[index.column()]
        if role == QtCore.Qt.ItemDataRole.CheckStateRole:
            value = QtCore.Qt.CheckState(value) == QtCore.Qt.CheckState.Checked
        elif role != QtCore.Qt.ItemDataRole.EditRole:
            return False
        if value == self.data(index, QtCore.Qt.ItemDataRole.EditRole) and not isinstance(
                value, bool):
            return False
        why = self.commit(index.row(), column, value)
        if why:
            self.refused.emit(why)
            return False
        return True

    def headerData(self, section, orientation, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if role != QtCore.Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == QtCore.Qt.Orientation.Horizontal:
            name = str(self._frame.columns[section])
            return self._headers.get(name, name)
        return str(section + 1)


class ChoiceDelegate(QtWidgets.QStyledItemDelegate):
    """Edits the cells of some columns with a list to choose from, and
    the others with a text field without a frame. An edit is taken when
    a choice is made, or when the text field is left (Enter, Tab or a
    click elsewhere), so that the editors can stay open.

    Args:
        choices: ``(row, column) -> [(text, value), ...]``, or None for
            the usual text field; a value None makes the list editable.
    """

    def __init__(self, choices, parent=None):
        super().__init__(parent)
        self.choices = choices

    def _choices(self, index):
        column = index.model().frame().columns[index.column()]
        return self.choices(index.row(), column)

    def createEditor(self, parent, option, index):
        choices = self._choices(index)
        if choices is None:
            editor = super().createEditor(parent, option, index)
            if isinstance(editor, QtWidgets.QLineEdit):
                editor.setFrame(False)
            return editor
        combo = QtWidgets.QComboBox(parent)
        combo.setEditable(any(value is None for _, value in choices))
        self._fill(combo, choices)
        combo.activated.connect(lambda _: self.commitData.emit(combo))
        if combo.isEditable():
            combo.lineEdit().editingFinished.connect(lambda: self.commitData.emit(combo))
        return combo

    @staticmethod
    def _fill(combo, choices) -> None:
        """Put the choices in a list, when they changed."""
        items = [(text, value) for text, value in choices if value is not None]
        if items == [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]:
            return
        combo.blockSignals(True)
        combo.clear()
        for text, value in items:
            combo.addItem(text, value)
        combo.blockSignals(False)

    def setEditorData(self, editor, index):
        if isinstance(editor, QtWidgets.QLineEdit) and editor.hasFocus() and editor.isModified():
            return  # being typed in
        if not isinstance(editor, QtWidgets.QComboBox):
            return super().setEditorData(editor, index)
        # an editor stays open: its choices follow the other cells (the
        # channels that a reference can be)
        choices = self._choices(index)
        if choices is not None:
            self._fill(editor, choices)
        current = index.model().data(index, QtCore.Qt.ItemDataRole.EditRole)
        found = editor.findData(current)
        if found >= 0:
            editor.setCurrentIndex(found)
        elif editor.isEditable():
            editor.setEditText(current)

    def setModelData(self, editor, model, index):
        if not isinstance(editor, QtWidgets.QComboBox):
            return super().setModelData(editor, model, index)
        found = editor.findText(editor.currentText())
        value = editor.itemData(found) if found >= 0 else editor.currentText()
        model.setData(index, value)


def fit_columns(view: QtWidgets.QTableView, lists: dict | None = None) -> None:
    """Make each column of a table as wide as its header and its text,
    up to a limit.

    Args:
        lists: Column to the texts of the list its cells are edited
            with: the column fits them too, and the arrow of the list.
    """
    lists = lists or {}
    model = view.model()
    columns = model.columnCount()
    if not columns:
        return
    cells = view.fontMetrics()
    heads = view.horizontalHeader().fontMetrics()
    arrow = view.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_ScrollBarExtent) + 8
    rows = min(model.rowCount(), _FITTED_ROWS)
    for c in range(columns):
        head = str(model.headerData(c, QtCore.Qt.Orientation.Horizontal))
        width = heads.horizontalAdvance(head) + 16
        for r in range(rows):
            index = model.index(r, c)
            text = model.data(index, QtCore.Qt.ItemDataRole.EditRole)
            if text is None:
                text = model.data(index, QtCore.Qt.ItemDataRole.DisplayRole)
            if model.data(index, QtCore.Qt.ItemDataRole.CheckStateRole) is not None:
                width = max(width, 28)
            if text:
                width = max(width, cells.horizontalAdvance(str(text)) + 14)
        name = model.frame().columns[c] if hasattr(model, "frame") else head
        if name in lists:
            width = max([width] + [cells.horizontalAdvance(t) + 14 for t in lists[name]])
            width += arrow
        view.setColumnWidth(c, min(width, _WIDEST))


class TemplateEdit(QtWidgets.QLineEdit):
    """The text field of a name template; ``focused`` says it was entered,
    so that a part clicked goes into it."""

    focused = QtCore.Signal()

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.focused.emit()


class ImportWindow(QtWidgets.QMainWindow):
    """The Import tab: an import profile of a project, in four steps, and
    the import.

    Args:
        root: The project folder to open, or None.
        pool: The ``JobPool`` of the scan, the previews and the import;
            None makes one of a worker when it is first needed, closed
            with the window.

    Signals:
        projectOpened(str): A project was opened; its root.
        preprocessRequested(str): *Open in Preprocessing* was pressed
            after an import; the root of the project.
    """

    projectOpened = QtCore.Signal(str)
    preprocessRequested = QtCore.Signal(str)

    def __init__(self, root=None, *, pool: JobPool | None = None):
        super().__init__()
        self.setWindowTitle("behapy: import")
        self.session: ImportSession | None = None
        self._pool = pool
        self._own_pool = None
        self.scan_job = None
        self.import_job = None
        self.preview_job = None
        self._log_seen: dict = {}
        # the index in the plan of each row of the table of the plan
        self._plan_keys: list = []
        # the template field that a part clicked goes into
        self._target = None
        self._template_shape = None
        self.template_edits: dict = {}
        # the rows and columns each table was fitted to
        self._fitted: dict = {}
        # whether the plan shown is older than the profile: the plan is
        # made (which checks every row and looks for its file) only when
        # its step is shown, so that the other steps stay quick
        self._plan_stale = True
        self._build()
        self.log_handler = QtLogHandler(logging.INFO)
        self.log_handler.emitter.record.connect(self.log.add)
        logging.getLogger("behapy").addHandler(self.log_handler)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(POLL_MS)
        self.resize(1500, 950)
        theme().watch(self)
        if root is not None:
            self.open_project(root)

    @property
    def pool(self) -> JobPool:
        if self._pool is None:
            self._own_pool = self._pool = JobPool(1)
        return self._pool

    # ------------------------------------------------------------------
    # Building

    def _build(self) -> None:
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("import toolbar")
        self.open_action = toolbar.addAction("Open project…", self._choose_project)
        self.new_project_action = toolbar.addAction("New project…", self._new_project)
        toolbar.addSeparator()
        toolbar.addWidget(QtWidgets.QLabel(" Profile "))
        self.profile_box = QtWidgets.QComboBox()
        self.profile_box.setMinimumContentsLength(10)
        self.profile_box.activated.connect(self._profile_chosen)
        toolbar.addWidget(self.profile_box)
        self.new_profile_action = toolbar.addAction("New profile…", self._new_profile)
        self.map_action = toolbar.addAction("From session map…", self._from_map)
        self.map_action.setToolTip("Make the profile from a session map of tdt2bids, and its "
                                   "experiment.json")
        toolbar.addSeparator()
        self.undo_action = toolbar.addAction("Undo", self.undo)
        self.undo_action.setShortcut(QtGui.QKeySequence.StandardKey.Undo)
        self.redo_action = toolbar.addAction("Redo", self.redo)
        self.redo_action.setShortcuts(
            [QtGui.QKeySequence.StandardKey.Redo, QtGui.QKeySequence("Ctrl+Y")]
        )

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        self.project_label = QtWidgets.QLabel("No project is open: open one, or make a new one.")
        self.project_label.setWordWrap(True)
        layout.addWidget(self.project_label)
        bar = QtWidgets.QHBoxLayout()
        self.step_group = QtWidgets.QButtonGroup(self)
        self.step_buttons = []
        for i, title in enumerate(STEPS):
            button = QtWidgets.QToolButton()
            button.setText(f"{i + 1}  {title}")
            button.setCheckable(True)
            button.setAutoRaise(True)
            font = button.font()
            font.setPointSizeF(font.pointSizeF() * 1.15)
            button.setFont(font)
            self.step_group.addButton(button, i)
            self.step_buttons.append(button)
            bar.addWidget(button)
            if i < len(STEPS) - 1:
                bar.addWidget(QtWidgets.QLabel("›"))
        bar.addStretch(1)
        self.step_group.idClicked.connect(self.show_step)
        layout.addLayout(bar)
        self.hint = QtWidgets.QLabel("")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.pages = QtWidgets.QStackedWidget()
        for page in (self._source_page(), self._stores_page(), self._names_page(),
                     self._plan_page()):
            self.pages.addWidget(page)
        layout.addWidget(self.pages, 1)
        row = QtWidgets.QHBoxLayout()
        self.state = QtWidgets.QLabel("")
        self.state.setWordWrap(True)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumWidth(200)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.back_button = QtWidgets.QPushButton("Back")
        self.back_button.clicked.connect(lambda: self.show_step(self.step() - 1))
        self.next_button = QtWidgets.QPushButton("Next")
        self.next_button.clicked.connect(lambda: self.show_step(self.step() + 1))
        row.addWidget(self.state, 1)
        row.addWidget(self.progress)
        row.addWidget(self.cancel_button)
        row.addSpacing(20)
        row.addWidget(self.back_button)
        row.addWidget(self.next_button)
        layout.addLayout(row)
        self.setCentralWidget(central)

        self.log = LogPane()
        dock = QtWidgets.QDockWidget("Log", self)
        dock.setObjectName("import log")
        dock.setWidget(self.log)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [90], QtCore.Qt.Orientation.Vertical)
        self.show_step(0)
        self._update_actions()

    @staticmethod
    def _table(model) -> QtWidgets.QTableView:
        view = QtWidgets.QTableView()
        view.setModel(model)
        view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        view.verticalHeader().setDefaultSectionSize(
            view.fontMetrics().height() + 8)
        return view

    def _source_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        form = QtWidgets.QFormLayout()
        self.format_box = QtWidgets.QComboBox()
        for name, title in formats().items():
            self.format_box.addItem(title, name)
        self.format_box.activated.connect(
            lambda _: self._change(lambda s: s.update(format=self.format_box.currentData())))
        form.addRow("Format", self.format_box)
        row = QtWidgets.QHBoxLayout()
        self.folder = QtWidgets.QLineEdit()
        self.folder.setPlaceholderText("sourcedata of the project")
        self.folder.editingFinished.connect(
            lambda: self._change(lambda s: s.update(source_root=self.folder.text().strip())))
        browse = QtWidgets.QPushButton("Choose…")
        browse.clicked.connect(self._choose_folder)
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addRow("Folder of the sources", row)
        self.include = QtWidgets.QLineEdit()
        self.include.setPlaceholderText("every source; or patterns, as Rig1-*/*")
        self.include.editingFinished.connect(
            lambda: self._change(lambda s: s.update(include=self.include.text().split(","))))
        form.addRow("Only these", self.include)
        self.copy_sources = QtWidgets.QCheckBox("Copy each source into sourcedata/ first")
        self.copy_sources.toggled.connect(
            lambda on: self._change(lambda s: s.update(copy_sources=on)))
        form.addRow("", self.copy_sources)
        layout.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        self.scan_button = QtWidgets.QPushButton("Scan the sources")
        self.scan_button.clicked.connect(self.scan)
        row.addWidget(self.scan_button)
        self.sources_label = QtWidgets.QLabel("Not scanned yet.")
        row.addWidget(self.sources_label, 1)
        layout.addLayout(row)
        self.sources_model = FrameModel()
        self.sources_view = self._table(self.sources_model)
        self.sources_view.setToolTip("Right-click a source to leave it out of the import")
        self.sources_view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.sources_view.customContextMenuRequested.connect(self._sources_menu)
        layout.addWidget(self.sources_view, 1)
        return page

    def _stores_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.stores_model = EditableModel(self._commit_store, STORE_HEADERS, editors=True)
        self.stores_model.refused.connect(lambda why: self._set_state(why, error=True))
        self.stores_view = self._table(self.stores_model)
        self.stores_view.setItemDelegate(ChoiceDelegate(self._store_choices, self.stores_view))
        # each cell that can be edited has its editor open: rows as tall
        # as a list
        self.stores_view.verticalHeader().setDefaultSectionSize(
            QtWidgets.QComboBox().sizeHint().height() + 2)
        self.stores_view.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        layout.addWidget(self.stores_view, 1)
        return page

    def _names_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        page.setChildrenCollapsible(False)
        top = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(top)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("<b>What the scan found</b>"))
        self.metadata_model = FrameModel()
        self.metadata_view = self._table(self.metadata_model)
        self.metadata_view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectItems)
        self.metadata_view.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.metadata_view.selectionModel().currentChanged.connect(
            lambda *_: self._show_parts())
        layout.addWidget(self.metadata_view, 1)
        self.parts_row = QtWidgets.QHBoxLayout()
        self.parts_label = QtWidgets.QLabel("Click a value to see its parts.")
        self.parts_row.addWidget(self.parts_label)
        self.parts_row.addStretch(1)
        layout.addLayout(self.parts_row)
        self.part_buttons: list = []
        page.addWidget(top)

        middle = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(middle)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("<b>The names</b>"))
        self.templates = QtWidgets.QGridLayout()
        self.templates.setColumnStretch(1, 1)
        layout.addLayout(self.templates)
        row = QtWidgets.QHBoxLayout()
        self.short_ids = QtWidgets.QCheckBox("Complete short subject IDs (046139 and 40 give "
                                             "046139 and 046140)")
        self.short_ids.toggled.connect(lambda on: self._change(lambda s: s.set_short_ids(on)))
        self.dots = QtWidgets.QCheckBox("Turn _ and - into . (a name cannot hold _)")
        self.dots.toggled.connect(lambda on: self._change(lambda s: s.update(dots=on)))
        row.addWidget(self.short_ids)
        row.addWidget(self.dots)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        page.addWidget(middle)

        bottom = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(bottom)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("<b>What each source gets</b> (click a name to type "
                                          "it in)"))
        self.names_model = EditableModel(self._commit_names)
        self.names_model.refused.connect(lambda why: self._set_state(why, error=True))
        self.names_view = self._table(self.names_model)
        self.names_view.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectItems)
        self.names_view.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.CurrentChanged
            | QtWidgets.QAbstractItemView.EditTrigger.SelectedClicked
            | QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
            | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
            | QtWidgets.QAbstractItemView.EditTrigger.AnyKeyPressed)
        layout.addWidget(self.names_view, 1)
        page.addWidget(bottom)
        page.setSizes([300, 200, 300])
        return page

    def _plan_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        top = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(top)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Show"))
        self.filter_box = QtWidgets.QComboBox()
        self.filter_box.addItem("every row", "")
        for status in STATUSES:
            self.filter_box.addItem(status, status)
        self.filter_box.currentIndexChanged.connect(lambda _: self.show_plan())
        row.addWidget(self.filter_box)
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        row.addWidget(self.summary, 1)
        layout.addLayout(row)
        self.plan_model = FrameModel()
        self.plan_view = self._table(self.plan_model)
        self.plan_view.doubleClicked.connect(self._cell_double_clicked)
        self.plan_view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.plan_view.customContextMenuRequested.connect(self._plan_menu)
        self.plan_view.selectionModel().selectionChanged.connect(lambda *_: self._row_selected())
        layout.addWidget(self.plan_view, 3)
        self.problems = QtWidgets.QListWidget()
        self.problems.setToolTip("Click a problem to select its row")
        self.problems.itemClicked.connect(self._problem_clicked)
        self.problems.setMaximumHeight(110)
        layout.addWidget(self.problems)
        row = QtWidgets.QHBoxLayout()
        self.reimport_changed = QtWidgets.QCheckBox("Also the rows whose source changed")
        self.overwrite = QtWidgets.QCheckBox("Overwrite every file that exists")
        self.import_button = QtWidgets.QPushButton("Import")
        self.import_button.clicked.connect(lambda: self.start_import())
        self.preprocess_button = QtWidgets.QPushButton("Open in Preprocessing")
        self.preprocess_button.clicked.connect(
            lambda: self.preprocessRequested.emit(str(self.session.dataset.root)))
        for widget in (self.reimport_changed, self.overwrite):
            widget.toggled.connect(lambda _: self._update_actions())
            row.addWidget(widget)
        row.addStretch(1)
        row.addWidget(self.import_button)
        row.addWidget(self.preprocess_button)
        layout.addLayout(row)
        page.addWidget(top)
        preview = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(preview)
        layout.setContentsMargins(0, 0, 0, 0)
        self.preview_label = QtWidgets.QLabel("Select a row of a channel to see its recording.")
        self.preview_label.setWordWrap(True)
        self.trace = TraceView(gestures=False)
        layout.addWidget(self.preview_label)
        layout.addWidget(self.trace, 1)
        page.addWidget(preview)
        page.setSizes([520, 300])
        return page

    # ------------------------------------------------------------------
    # The steps

    def step(self) -> int:
        """The step shown, from 0."""
        return self.pages.currentIndex()

    def show_step(self, step: int) -> None:
        """Show one of the four steps (0 to 3)."""
        step = max(0, min(int(step), len(STEPS) - 1))
        self.pages.setCurrentIndex(step)
        self.step_buttons[step].setChecked(True)
        self.hint.setText(_HINTS[STEPS[step]])
        self.back_button.setEnabled(step > 0)
        self.next_button.setVisible(step < len(STEPS) - 1)
        if step < len(STEPS) - 1:
            self.next_button.setText(f"Next: {STEPS[step + 1]}")
        if step == len(STEPS) - 1 and self._plan_stale:
            self.show_plan()

    # ------------------------------------------------------------------
    # The project and the profile

    def _choose_project(self) -> None:
        root = QtWidgets.QFileDialog.getExistingDirectory(self, "Open a behapy project")
        if root:
            self.open_project(root)

    def _new_project(self) -> None:
        root = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose or make the folder of the new project")
        if root:
            self.new_project(root)

    def new_project(self, root) -> None:
        """Make a project in a folder (``Dataset.create``) and open it."""
        Dataset.create(root)
        logger.info(f"Made the project {root}.")
        self.open_project(root)

    def open_project(self, root) -> None:
        """Open a project: its first import profile, or a new one."""
        self.cancel()
        self.session = ImportSession(root)
        self.project_label.setText(f"Project: {self.session.dataset.root}")
        self.setWindowTitle(f"behapy: import {self.session.dataset.root}")
        self.preprocess_button.setEnabled(False)
        self._set_state("")
        self._template_shape = None
        self.show_profile()
        self.show_step(0)
        logger.info(f"Opened the project {self.session.dataset.root} for import.")
        self.projectOpened.emit(str(self.session.dataset.root))

    @property
    def root(self):
        return None if self.session is None else self.session.dataset.root

    def _profile_chosen(self, index: int) -> None:
        name = self.profile_box.itemText(index)
        if self.session is None or name == self.session.name:
            return
        try:
            self.session.open_profile(name)
        except (OSError, ValueError) as e:
            self._set_state(f"The profile {name} cannot be read: {e}", error=True)
        self._template_shape = None
        self.show_profile()

    def _new_profile(self) -> None:
        if self.session is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "New profile", "Name (letters, digits and -):")
        if ok and name:
            self.new_profile(name.strip(), self.format_box.currentData())

    def new_profile(self, name: str, fmt: str = "tdt") -> None:
        try:
            self.session.new_profile(name, fmt)
        except ValueError as e:
            self._set_state(str(e), error=True)
            return
        self.session.save_profile()
        self._template_shape = None
        self.show_profile()
        self.show_step(0)

    def _from_map(self) -> None:
        if self.session is None:
            return
        map_fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "A session map of tdt2bids", str(self.session.dataset.root / "etc"),
            "CSV files (*.csv)")
        if not map_fn:
            return
        experiment_fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Its experiment.json (Cancel for none)", str(self.session.dataset.root / "etc"),
            "JSON files (*.json)")
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "The folder that the blocks of the map are relative to",
            str(self.session.dataset.root))
        self.from_session_map(map_fn, experiment_fn or None, folder or None)

    def from_session_map(self, map_fn, experiment_fn=None, folder=None) -> None:
        """Make the profile from a session map (``ImportSession.from_session_map``)."""
        self._change(lambda s: s.from_session_map(map_fn, experiment_fn, folder))

    def _choose_folder(self) -> None:
        if self.session is None:
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "The folder of the sources", self.session.source_root())
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder) -> None:
        """Take the folder of the sources: relative to the project when it
        is in it."""
        root = relative_root(self.session.dataset, folder)
        self._change(lambda s: s.update(source_root=root))

    # ------------------------------------------------------------------
    # Changes

    def _change(self, edit) -> bool:
        """Run an edit of the session, write the profile, and show it.
        Returns whether it changed the profile."""
        if self.session is None:
            return False
        try:
            changed = edit(self.session)
        except (ValueError, KeyError, OSError) as e:
            self._set_state(str(e).strip("'\""), error=True)
            self.show_profile()
            return False
        if changed:
            self._saved()
        self.show_profile()
        return bool(changed)

    def _saved(self) -> None:
        try:
            self.session.save_profile()
        except (OSError, ValueError) as e:
            self._set_state(f"The profile is not written: {e}", error=True)

    def undo(self) -> None:
        if self.session is not None and self.session.undo():
            self._saved()
            self.show_profile()

    def redo(self) -> None:
        if self.session is not None and self.session.redo():
            self._saved()
            self.show_profile()

    def set_store(self, store: str, in_box: str = "", **values) -> bool:
        """Change the role of a store (``ImportSession.set_store``)."""
        return self._change(lambda s: s.set_store(store, in_box, **values))

    def set_names(self, source: str, box: str = "", **values) -> bool:
        """Type in names of a source (``ImportSession.set_names``)."""
        return self._change(lambda s: s.set_names(source, box, **values))

    def set_template(self, name: str, template) -> bool:
        """Set the template of a name (``ImportSession.set_name``)."""
        return self._change(lambda s: s.set_name(name, template))

    # ------------------------------------------------------------------
    # Showing the profile, the scan and the plan

    def show_profile(self) -> None:
        """Show the profile, the sources, the stores, the names and the
        plan."""
        session = self.session
        if session is None:
            self._update_actions()
            return
        profile = session.profile
        self.profile_box.blockSignals(True)
        self.profile_box.clear()
        names = session.profiles()
        if session.name not in names:
            names = names + [session.name]
        self.profile_box.addItems(names)
        self.profile_box.setCurrentText(session.name)
        self.profile_box.blockSignals(False)
        for widget, value in ((self.folder, profile.source_root),
                              (self.include, ", ".join(profile.include))):
            if not widget.hasFocus():
                widget.setText(value)
        self.format_box.setCurrentIndex(max(self.format_box.findData(profile.format), 0))
        for box, on in ((self.copy_sources, profile.copy_sources),
                        (self.short_ids, profile.short_ids), (self.dots, profile.dots)):
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        self._show_sources()
        self._show_stores()
        self._show_metadata()
        self._show_templates()
        self._show_names()
        if self.step() == len(STEPS) - 1:
            self.show_plan()
        else:
            self._plan_stale = True
            self.step_buttons[3].setText("4  Plan and import")
        self._update_actions()

    def _show_sources(self) -> None:
        session = self.session
        table = session.sources_table()
        # what the scan found in each source is the table of the Names step
        table = table.loc[:, [c for c in table.columns if not c.startswith("notes.")]]
        self.sources_model.set_frame(table if len(table) else None)
        self._fit(self.sources_view)
        if session.sources:
            problems = sum(1 for s in session.sources if s.problem)
            self.sources_label.setText(
                f"{len(session.sources)} sources in {session.source_root()}"
                + (f", {problems} that cannot be scanned" if problems else "") + ".")
        else:
            self.sources_label.setText(f"Not scanned yet: the scan reads "
                                       f"{session.source_root()}.")

    def selected_sources(self) -> list:
        """The sources selected in the table of the sources."""
        rows = sorted(r.row() for r in self.sources_view.selectionModel().selectedRows())
        frame = self.sources_model.frame()
        if "source" not in frame.columns:
            return []
        return [frame["source"].iloc[r] for r in rows]

    # -- the stores

    def _show_stores(self) -> None:
        stores = self.session.stores()
        frame = stores.loc[:, list(STORE_SHOWN)]
        marks = {}
        for i, row in frame.iterrows():
            role = row["role"]
            for column in STREAM_COLUMNS + EVENT_COLUMNS:
                applies = ((role in STREAM_TYPES and column in STREAM_COLUMNS)
                           or (role == "events" and column in EVENT_COLUMNS))
                if not applies:
                    marks[(i, column)] = ("off", "Give the store a role first"
                                          if not role else "Not for this role")
        self.stores_model.set_frame(frame if len(frame) else None,
                                    editable=self._store_editable, marks=marks)
        self._sync_editors()
        decodes = list(importer(self.session.profile.format).decodes)
        self._fit(self.stores_view, {"role": [r or NO_ROLE for r in ROLES], "decode": decodes,
                                     "reference": []})

    def _sync_editors(self) -> None:
        """Open an editor on each cell of the stores that can be edited,
        and close those on cells that no longer can."""
        model, view = self.stores_model, self.stores_view
        for r in range(model.rowCount()):
            for c in range(model.columnCount()):
                index = model.index(r, c)
                wanted = bool(model.flags(index) & QtCore.Qt.ItemFlag.ItemIsEditable)
                if wanted and not view.isPersistentEditorOpen(index):
                    view.openPersistentEditor(index)
                    # the view selects the text of an editor it opens, as
                    # for one about to be typed in; these stay open
                    editor = view.indexWidget(index)
                    if isinstance(editor, QtWidgets.QComboBox):
                        editor = editor.lineEdit()
                    if isinstance(editor, QtWidgets.QLineEdit):
                        editor.deselect()
                elif not wanted and view.isPersistentEditorOpen(index):
                    view.closePersistentEditor(index)

    def _fit(self, view, lists=None) -> None:
        """Fit the columns of a table to their text when its rows or
        columns changed; otherwise they keep their widths."""
        model = view.model()
        shape = (model.rowCount(), tuple(
            model.headerData(c, QtCore.Qt.Orientation.Horizontal)
            for c in range(model.columnCount())))
        if self._fitted.get(id(view)) != shape:
            self._fitted[id(view)] = shape
            fit_columns(view, lists)

    def _store_editable(self, row: int, column: str) -> bool:
        role = self.stores_model.frame().at[row, "role"]
        if column == "role":
            return True
        if role in STREAM_TYPES:
            return column in STREAM_COLUMNS
        if role == "events":
            return column in EVENT_COLUMNS
        return False

    def _store_choices(self, row: int, column: str):
        if self.session is None:
            return None
        if column == "role":
            return [(role or NO_ROLE, role) for role in ROLES]
        if column == "decode":
            return [(d, d) for d in importer(self.session.profile.format).decodes]
        if column == "reference":
            # the channels of the box (every box, for a store of none)
            frame = self.stores_model.frame()
            box, own = frame.at[row, "box"], frame.at[row, "channel"]
            channels = sorted({c for c, b, r in zip(frame["channel"], frame["box"], frame["role"])
                               if c and c != own and r in STREAM_TYPES
                               and (not box or b in (box, ""))})
            return [("none", "")] + [(c, c) for c in channels] + [("", None)]
        return None

    def _commit_store(self, row: int, column: str, value) -> str:
        frame = self.stores_model.frame()
        store, box = frame.at[row, "store"], frame.at[row, "box"]
        if column == "store_channel":
            text = str(value).strip()
            if text and not text.isdigit():
                return f"The store channel is a number, not {text!r}."
            value = int(text) if text else None
        try:
            self.session.set_store(store, box, **{column: value})
        except ValueError as e:
            return f"{store}: {e}"
        self._saved()
        QtCore.QTimer.singleShot(0, self.show_profile)
        return ""

    # -- the names

    def _show_metadata(self) -> None:
        metadata = self.session.metadata()
        current = self.metadata_view.currentIndex()
        self.metadata_model.set_frame(metadata if len(metadata) else None)
        self._fit(self.metadata_view)
        if current.isValid() and current.row() < self.metadata_model.rowCount() \
                and current.column() < self.metadata_model.columnCount():
            self.metadata_view.setCurrentIndex(
                self.metadata_model.index(current.row(), current.column()))

    def select_value(self, source: str, field: str) -> None:
        """Select a value of the metadata table, and show its parts."""
        frame = self.metadata_model.frame()
        rows = np.flatnonzero(frame["source"] == source)
        self.metadata_view.setCurrentIndex(
            self.metadata_model.index(int(rows[0]), list(frame.columns).index(field)))

    def _show_parts(self) -> None:
        for button in self.part_buttons:
            self.parts_row.removeWidget(button)
            button.deleteLater()
        self.part_buttons = []
        index = self.metadata_view.currentIndex()
        frame = self.metadata_model.frame()
        if not index.isValid() or self.session is None or not len(frame):
            self.parts_label.setText("Click a value to see its parts.")
            return
        source = frame["source"].iloc[index.row()]
        field = frame.columns[index.column()]
        try:
            parts = self.session.parts_of(source, field)
        except KeyError:
            self.parts_label.setText(f"{source} has no {field}.")
            return
        self.parts_label.setText("Click one to put it in the name being edited:")
        for i, (reference, text) in enumerate(parts):
            button = QtWidgets.QPushButton(f"{{{reference}}}  {text}")
            button.setToolTip(f"Puts {{{reference}}} in the name being edited")
            button.clicked.connect(lambda _, r=reference: self.insert_reference(r))
            self.parts_row.insertWidget(1 + i, button)
            self.part_buttons.append(button)

    def insert_reference(self, reference: str) -> None:
        """Put ``{reference}`` in the template field last entered (the
        subject when none was), and take the template."""
        edits = self._all_template_edits()
        if not edits:
            return
        edit = self._target if self._target in edits else edits[0]
        edit.insert(f"{{{reference}}}")
        self._take_template(edit.property("name"))
        edit.setFocus()

    def part_texts(self) -> list:
        """The texts of the parts shown (for scripts and tests)."""
        return [b.text() for b in self.part_buttons]

    def _all_template_edits(self) -> list:
        return [e for edits in self.template_edits.values() for e in edits.values()]

    def _show_templates(self) -> None:
        session = self.session
        names = session.profile.names
        boxes = session.boxes()
        shape = (tuple(boxes), tuple((n, tuple(names[n]) if isinstance(names.get(n), dict)
                                      else None) for n in NAME_FIELDS))
        if shape != self._template_shape:
            self._build_templates(names, boxes)
            self._template_shape = shape
        for name, edits in self.template_edits.items():
            template = names.get(name, "")
            for box, edit in edits.items():
                text = template.get(box, "") if isinstance(template, dict) else template
                if not edit.hasFocus() and edit.text() != text:
                    edit.setText(text)
        self.short_ids.setVisible(isinstance(names.get("subject"), dict))

    def _build_templates(self, names: dict, boxes: list) -> None:
        while self.templates.count():
            item = self.templates.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
            elif item.layout() is not None:
                while item.layout().count():
                    inner = item.layout().takeAt(0)
                    if inner.widget() is not None:
                        inner.widget().deleteLater()
        self.template_edits = {}
        self.per_box = {}
        for line, name in enumerate(NAME_FIELDS):
            template = names.get(name, "")
            self.templates.addWidget(QtWidgets.QLabel(name.capitalize()), line, 0)
            row = QtWidgets.QHBoxLayout()
            edits = {}
            keys = list(template) if isinstance(template, dict) else [""]
            for box in keys:
                if box:
                    row.addWidget(QtWidgets.QLabel(f"box {box}"))
                edit = TemplateEdit()
                edit.setProperty("name", name)
                edit.setPlaceholderText("text, and parts clicked above, as {path.2}")
                edit.focused.connect(lambda e=edit: setattr(self, "_target", e))
                edit.editingFinished.connect(lambda n=name: self._take_template(n))
                row.addWidget(edit, 1)
                edits[box] = edit
            self.templates.addLayout(row, line, 1)
            per_box = QtWidgets.QCheckBox("per box")
            per_box.setToolTip("A template for each box of the rig")
            per_box.setChecked(isinstance(template, dict))
            per_box.setVisible(bool(boxes) or isinstance(template, dict))
            per_box.toggled.connect(
                lambda on, n=name: self._change(lambda s: s.set_per_box(n, on)))
            self.templates.addWidget(per_box, line, 2)
            self.template_edits[name] = edits
            self.per_box[name] = per_box

    def _take_template(self, name: str) -> None:
        edits = self.template_edits.get(name, {})
        if list(edits) == [""]:
            template = edits[""].text()
        else:
            template = {box: edit.text() for box, edit in edits.items()}
        current = self.session.profile.names.get(name, "")
        if template != current:
            self.set_template(name, template)

    def _show_names(self) -> None:
        table = self.session.names_table()
        frame = table.loc[:, ["source", "box", *NAME_FIELDS]]
        if not any(table["box"]):
            frame = frame.drop(columns="box")
        marks = {}
        for i, row in table.iterrows():
            edited = set(filter(None, row["edited"].split(",")))
            for name in NAME_FIELDS:
                if name in edited:
                    marks[(i, name)] = ("edited", "Typed in by hand; empty takes it back")
                elif not row[name]:
                    problem = next((p for p in row["problem"].split("; ") if f"no {name}" in p),
                                   row["problem"])
                    marks[(i, name)] = ("error", problem)
        self.names_model.set_frame(frame if len(frame) else None,
                                   editable=lambda r, c: c in NAME_FIELDS, marks=marks)
        self._fit(self.names_view)

    def _commit_names(self, row: int, column: str, value) -> str:
        frame = self.names_model.frame()
        source = frame.at[row, "source"]
        box = frame.at[row, "box"] if "box" in frame.columns else ""
        try:
            self.session.set_names(source, box, **{column: str(value)})
        except ValueError as e:
            return str(e)
        self._saved()
        QtCore.QTimer.singleShot(0, self.show_profile)
        return ""

    # -- the plan

    def show_plan(self) -> None:
        """Show the plan, its summary and its problems."""
        if self.session is None:
            return
        self._plan_stale = False
        plan, status = self.session.plan
        shown = plan.assign(status=status)
        edited = plan["edited"].str.split(",")
        for column in EDITABLE:
            marked = edited.map(lambda columns, c=column: c in columns).astype(bool)
            if marked.any():
                shown.loc[marked, column] = shown.loc[marked, column].astype(str) + " *"
        wanted = self.filter_box.currentData()
        if wanted:
            shown = shown[status == wanted]
        selected = self.selected_rows()
        self._plan_keys = list(shown.index)
        shown = shown.loc[:, list(PLAN_SHOWN)].reset_index(drop=True)
        self.plan_model.set_frame(shown if len(shown) else None)
        self._fit(self.plan_view)
        self._select_rows(selected)
        counts = self.session.counts()
        sources = plan["source"].nunique() if len(plan) else 0
        if counts:
            text = (f"{len(plan)} rows from {sources} sources: "
                    + ", ".join(f"{counts[s]} {s}" for s in STATUSES if s in counts) + ".")
        else:
            text = "No rows yet: scan the sources and give their stores roles."
        self.summary.setText(text)
        self.step_buttons[3].setText(
            f"4  Plan and import ({counts.get('new', 0)} new"
            + (f", {counts['problem']} problems" if counts.get("problem") else "") + ")"
            if counts else "4  Plan and import")
        self.problems.clear()
        for i in plan.index[status == "problem"]:
            row = plan.loc[i]
            where = f"{row['source']}, {row['store']}" if row["store"] else row["source"]
            item = QtWidgets.QListWidgetItem(f"{where}: {row['problem']}")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, int(i))
            self.problems.addItem(item)
        self.problems.setVisible(self.problems.count() > 0)
        self._update_actions()

    def selected_rows(self) -> list:
        """The rows of the plan that are selected, by their index."""
        rows = sorted(r.row() for r in self.plan_view.selectionModel().selectedRows())
        return [self._plan_keys[r] for r in rows if r < len(self._plan_keys)]

    def _row_of(self, key) -> int | None:
        """The row of the table that shows a row of the plan, or None."""
        try:
            return self._plan_keys.index(key)
        except ValueError:
            return None

    def _select_rows(self, keys) -> None:
        selection = QtCore.QItemSelection()
        for key in keys:
            row = self._row_of(key)
            if row is not None:
                index = self.plan_model.index(row, 0)
                selection.select(index, index)
        self.plan_view.selectionModel().blockSignals(True)
        self.plan_view.selectionModel().select(
            selection, QtCore.QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QtCore.QItemSelectionModel.SelectionFlag.Rows)
        self.plan_view.selectionModel().blockSignals(False)

    def select_row(self, key) -> None:
        """Select one row of the plan, showing every row when the filter
        hides it."""
        if self._row_of(key) is None:
            self.filter_box.setCurrentIndex(0)
        row = self._row_of(key)
        if row is not None:
            self.plan_view.selectRow(row)

    def _problem_clicked(self, item) -> None:
        self.select_row(item.data(QtCore.Qt.ItemDataRole.UserRole))

    def _cell_double_clicked(self, index) -> None:
        column = self.plan_model.headerData(index.column(), QtCore.Qt.Orientation.Horizontal)
        if column not in EDITABLE or self.session is None:
            return
        key = self._plan_keys[index.row()]
        current = self.session.plan[0].loc[key, column]
        rows = self.selected_rows() or [key]
        if key not in rows:
            rows = [key]
        value, ok = QtWidgets.QInputDialog.getText(
            self, f"Change the {column}",
            f"The {column} of {len(rows)} row{'s' if len(rows) > 1 else ''} "
            "(empty takes the change back):", text=str(current))
        if ok:
            self.edit_rows(rows, **{column: value.strip()})

    def edit_rows(self, rows, **values) -> None:
        """Change rows of the plan by hand (``ImportSession.edit_rows``)."""
        self._change(lambda s: s.edit_rows(rows, **values))

    def skip_rows(self, rows, skip: bool = True) -> None:
        self._change(lambda s: s.skip_rows(rows, skip))

    def skip_sources(self, sources, skip: bool = True) -> None:
        self._change(lambda s: s.skip_sources(sources, skip))

    def _plan_menu(self, pos) -> None:
        rows = self.selected_rows()
        if not rows or self.session is None:
            return
        plan, _ = self.session.plan
        sources = sorted(set(plan.loc[rows, "source"]))
        menu = QtWidgets.QMenu(self)
        menu.addAction("Leave the rows out", lambda: self.skip_rows(rows))
        menu.addAction("Take the rows back", lambda: self.skip_rows(rows, False))
        menu.addSeparator()
        menu.addAction(f"Leave out {'the source' if len(sources) == 1 else 'their sources'}",
                       lambda: self.skip_sources(sources))
        menu.addAction("Take the sources back", lambda: self.skip_sources(sources, False))
        menu.exec(self.plan_view.viewport().mapToGlobal(pos))

    def _sources_menu(self, pos) -> None:
        sources = self.selected_sources()
        if not sources:
            return
        what = "the source" if len(sources) == 1 else f"the {len(sources)} sources"
        menu = QtWidgets.QMenu(self)
        menu.addAction(f"Leave {what} out", lambda: self.skip_sources(sources))
        menu.addAction(f"Take {what} back", lambda: self.skip_sources(sources, False))
        menu.exec(self.sources_view.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------
    # The jobs: scan, preview, import

    def _submit(self, call, label: str):
        fn, args, kwargs = call
        job = self.pool.submit(fn, *args, **kwargs)
        job.label = label
        return job

    def scan(self) -> None:
        """Scan the sources of the profile in a worker."""
        if self.session is None or self._busy():
            return
        self.scan_job = self._submit(self.session.scan_call(), "scan")
        self.progress.setRange(0, 0)
        self._set_state(f"Scanning {self.session.source_root()}…")
        self._update_actions()

    def _row_selected(self) -> None:
        rows = self.selected_rows()
        if len(rows) != 1 or self.session is None:
            return
        plan, _ = self.session.plan
        if rows[0] not in plan.index or plan.loc[rows[0], "kind"] != "stream":
            return
        self.preview(rows[0])

    def preview(self, row) -> None:
        """Read the channels of the recording of a row, in a worker, and
        draw them."""
        if self.preview_job is not None and not self.preview_job[0].finished:
            self.pool.cancel(self.preview_job[0])
        recording = self.session.recording_rows(row)
        job = self._submit(self.session.preview_call(row), "preview")
        self.preview_job = (job, recording)
        first = recording.iloc[0]
        self.preview_label.setText(
            f"Reading sub-{first['subject']} ses-{first['session']} label-{first['label']} "
            f"from {first['source']}…")

    def _preview_done(self, job, recording) -> None:
        self.trace.clear()
        if job.state is not JobState.DONE:
            self.preview_label.setText(f"The recording cannot be read: {job.error}")
            return
        first = recording.iloc[0]
        lines = []
        for _, r in recording.iterrows():
            key = (r["store"], None if pd.isna(r["store_channel"]) else int(r["store_channel"]))
            data = job.result.get(key)
            if data is None or isinstance(data, str):
                lines.append(f"{r['store']}: {data or 'not read'}")
                continue
            samples = np.asarray(data.samples, dtype=float)
            time = data.start_time + np.arange(len(samples)) / data.fs
            plot = self.trace.add_plot(f"{r['channel']} ({r['store']})")
            self.trace.add_curve(plot, r["channel"], time, samples, channel_color(r["channel"]))
        self.trace.show_all()
        self.preview_label.setText(
            f"sub-{first['subject']} ses-{first['session']} label-{first['label']} from "
            f"{first['source']}, as recorded" + ("; " + "; ".join(lines) if lines else "."))

    def start_import(self, confirm: bool = True) -> bool:
        """Import the rows chosen; with *Overwrite*, the files replaced are
        listed first (``confirm``). Returns whether it started."""
        if self.session is None or self._busy():
            return False
        reimport, overwrite = self.reimport_changed.isChecked(), self.overwrite.isChecked()
        chosen = self.session.chosen(reimport, overwrite)
        if not chosen.any():
            self._set_state("Nothing to import: every row is imported, skipped or has a "
                            "problem.", error=True)
            return False
        replaced = self.session.replaced(reimport, overwrite)
        if confirm and len(replaced) and not self.confirm_replace(replaced):
            return False
        self.import_job = self._submit(self.session.import_call(reimport, overwrite), "import")
        sources = self.session.plan[0].loc[chosen[chosen].index, "source"].nunique()
        self.progress.setRange(0, max(sources, 1))
        self.progress.setValue(0)
        self._set_state(f"Importing {int(chosen.sum())} files from {sources} sources…")
        self._update_actions()
        return True

    def confirm_replace(self, replaced: pd.DataFrame) -> bool:
        """Ask before files are replaced; lists them, with the rejected
        intervals and the stored results that depend on them."""
        lines = []
        for _, r in replaced.head(_LISTED).iterrows():
            notes = []
            if r["rejections"]:
                notes.append("has rejected intervals")
            if r["stored"]:
                notes.append(f"stored in {r['stored']}")
            lines.append(f"{r['file']} ({r['status']}" + "".join(f"; {n}" for n in notes) + ")")
        if len(replaced) > _LISTED:
            lines.append(f"… and {len(replaced) - _LISTED} more")
        rejections = int(replaced["rejections"].sum())
        text = (
            f"The import replaces {len(replaced)} files:\n\n" + "\n".join(lines)
            + ("\n\nRejected intervals were made on the traces that are replaced; they stay. "
               "Stored results made from them will be reported stale." if rejections else "")
        )
        answer = QtWidgets.QMessageBox.question(self, "Replace files?", text)
        return answer == QtWidgets.QMessageBox.StandardButton.Yes

    def cancel(self) -> None:
        """Stop the scan or the import; what the import wrote stays."""
        for attr in ("scan_job", "import_job"):
            job = getattr(self, attr)
            if job is not None and not job.finished:
                self.pool.cancel(job)
                self._set_state("Cancelled; what was written stays." if attr == "import_job"
                                else "The scan was cancelled.", error=True)
                if attr == "import_job" and self.session is not None:
                    self.session.refresh()
                    self.show_plan()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._update_actions()

    def _busy(self) -> bool:
        return any(job is not None and not job.finished for job in (self.scan_job, self.import_job))

    def poll(self) -> list:
        """Read what the worker sent: progress, log records and results."""
        if self._pool is None:
            return []
        changed = self._pool.poll(0)
        for job in changed:
            seen = self._log_seen.get(job.id, 0)
            for entry in job.logs[seen:]:
                self.log.add(entry.level, entry.logger, entry.message, entry.created, job.label)
            self._log_seen[job.id] = len(job.logs)
            if job is self.scan_job:
                self._scan_changed(job)
            elif job is self.import_job:
                self._import_changed(job)
            elif self.preview_job is not None and job is self.preview_job[0] and job.finished:
                self._preview_done(*self.preview_job)
        return changed

    def _scan_changed(self, job) -> None:
        if job.progress:
            done, total, source = job.progress
            self.progress.setRange(0, max(total, 1))
            self.progress.setValue(done)
            self._set_state(f"Scanned {done} of {total}: {source}")
        if job.state is JobState.DONE:
            self.session.set_sources(job.result)
            self._set_state(f"Scanned {len(job.result)} sources.")
            self.show_profile()
        elif job.state is JobState.FAILED:
            self._set_state(f"The scan failed: {job.error}", error=True)
        self._update_actions()

    def _import_changed(self, job) -> None:
        if job.progress:
            done, total, source = job.progress
            self.progress.setRange(0, max(total, 1))
            self.progress.setValue(done)
            self._set_state(f"Imported {done} of {total} sources: {source}")
        if job.state is JobState.DONE:
            result = job.result
            record = self.session.finish_import(result)
            self._set_state(f"{result}." + (f" The record is {record}." if record else ""),
                            error=bool(result.failed))
            self.preprocess_button.setEnabled(result.written > 0)
            self.show_plan()
        elif job.state is JobState.FAILED:
            self.session.refresh()
            self._set_state(f"The import failed: {job.error}", error=True)
            self.show_plan()
        self._update_actions()

    def wait_for(self, job, timeout: float = 60.0) -> None:
        """Poll until ``job`` has finished (for scripts and tests)."""
        deadline = QtCore.QDeadlineTimer(int(timeout * 1000))
        while not job.finished:
            if deadline.hasExpired():
                raise TimeoutError(f"{job.label} has not finished.")
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 50)
            self.poll()
        self.poll()

    # ------------------------------------------------------------------

    def _set_state(self, text: str, error: bool = False) -> None:
        self.state.setStyleSheet(error_style() if error else "")
        self.state.setText(text)

    def _update_actions(self) -> None:
        open_ = self.session is not None
        busy = self._busy()
        for action in (self.new_profile_action, self.map_action):
            action.setEnabled(open_ and not busy)
        self.scan_button.setEnabled(open_ and not busy)
        self.undo_action.setEnabled(open_ and self.session.can_undo())
        self.redo_action.setEnabled(open_ and self.session.can_redo())
        self.profile_box.setEnabled(open_ and not busy)
        self.import_button.setEnabled(open_ and not busy)
        self.cancel_button.setVisible(busy)
        self.progress.setVisible(busy)
        self.pages.setEnabled(open_)
        if not open_:
            self.preprocess_button.setEnabled(False)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        logging.getLogger("behapy").removeHandler(self.log_handler)
        if self._own_pool is not None:
            self._own_pool.close()
        super().closeEvent(event)
