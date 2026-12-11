"""The Import tab of the desktop app: instrument data into ``rawdata/``
of a project, with an import profile.

The window is a client of ``behapy.workbench.ImportSession``: the left
side edits the profile (the source, the roles of the stores, the rules
of the names), the right side shows the plan with the status of each
row, a preview of the channels of the selected recording, and runs the
import. Every change of the profile is written at once, with undo and
redo; the scan, the preview and the import run in a ``JobPool``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import Dataset
from behapy.importers import NAME_FIELDS, STATUSES, STREAM_TYPES, importer, relative_root
from behapy.workbench import ImportSession, JobPool, JobState
from behapy.workbench.imports import formats

from .theme import error_style, theme
from .trace import TraceView, channel_color
from .widgets import FrameModel, LogPane, QtLogHandler

__all__ = ["ImportWindow", "NamesForm", "StoreForm"]

logger = logging.getLogger(__name__)

# How often the window reads what the workers sent, in ms
POLL_MS = 100
# The columns of the plan that the table shows, in order
PLAN_SHOWN = ("source", "box", "store", "subject", "session", "task", "run", "label",
              "channel", "type", "reference", "events", "status", "problem")
# The columns of the plan that can be edited by hand
EDITABLE = NAME_FIELDS + ("label", "channel", "type", "reference", "events")
# The roles a store can be given in the form; "" leaves it out
ROLES = ("",) + STREAM_TYPES + ("events",)
# Where a name can come from, as the form names it
RULE_TITLES = {
    "value": "fixed value",
    "path": "pattern on the path",
    "notes": "field of the source",
    "start": "start date",
    "subject": "from the subject",
    "session": "from the session",
    "task": "from the task",
}
# What the text field of a rule holds, by where the name comes from
RULE_TEXT = {"value": "value", "path": "pattern", "notes": "pattern (optional)",
             "start": "format, as %Y%m%d"}
# The most files the question before an overwrite lists
_LISTED = 15


def _parse_names(text: str) -> dict:
    """``"0: lp, 1: mag"`` as ``{"0": "lp", "1": "mag"}``."""
    names = {}
    for part in text.replace("\n", ",").split(","):
        if not part.strip():
            continue
        if ":" not in part:
            raise ValueError(f"{part.strip()!r} is not '<value>: <name>'")
        key, name = part.split(":", 1)
        if key.strip() and name.strip():
            names[key.strip()] = name.strip()
    return names


def _names_text(names: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in names.items())


class StoreForm(QtWidgets.QWidget):
    """The role of one store: a channel of a recording, an events file of
    a run, or nothing.

    Signals:
        applied(store, role, previous_box, values): ``Set`` was pressed;
            ``role`` is ``"stream"``, ``"events"`` or ``""``, and
            ``values`` those of a ``StreamStore`` or an ``EventStore``.
    """

    applied = QtCore.Signal(str, str, str, dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.store = ""
        self.previous_box = ""
        self.title = QtWidgets.QLabel("Select a store.")
        self.role = QtWidgets.QComboBox()
        for role in ROLES:
            self.role.addItem(role or "leave out", role)
        self.role.currentIndexChanged.connect(self._show_fields)
        self.box = QtWidgets.QLineEdit()
        self.box.setPlaceholderText("every box")
        self.box.setToolTip("The box of the rig that the store belongs to, such as A; "
                            "empty for a store that every box shares")
        self.channel = QtWidgets.QLineEdit()
        self.reference = QtWidgets.QComboBox()
        self.reference.setEditable(True)
        self.label = QtWidgets.QLineEdit()
        self.label.setToolTip("The recording site, the label of the recording")
        self.store_channel = QtWidgets.QSpinBox()
        self.store_channel.setRange(0, 64)
        self.store_channel.setSpecialValueText("the only one")
        self.store_channel.setToolTip("The channel to take of a store of several")
        self.events = QtWidgets.QLineEdit("events")
        self.events.setToolTip("The name of the events file: 'events' is the file that "
                               "event extraction reads; another, such as 'sync', is kept apart")
        self.decode = QtWidgets.QComboBox()
        self.invert = QtWidgets.QCheckBox("A bit is on when it is 0")
        self.names = QtWidgets.QLineEdit()
        self.names.setPlaceholderText("0: lp, 1: mag")
        self.names.setToolTip("The name of each bit (from 0) or value; one without a name "
                              "keeps its number")
        self.set_button = QtWidgets.QPushButton("Set")
        self.set_button.clicked.connect(self._apply)
        self.message = QtWidgets.QLabel("")
        self.message.setWordWrap(True)
        layout = QtWidgets.QFormLayout(self)
        layout.addRow(self.title)
        layout.addRow("Role", self.role)
        layout.addRow("Box", self.box)
        self._stream_rows = [("Channel", self.channel), ("Reference", self.reference),
                             ("Label", self.label), ("Store channel", self.store_channel)]
        self._event_rows = [("Events file", self.events), ("Decode", self.decode),
                            ("Names", self.names), ("", self.invert)]
        for title, widget in self._stream_rows + self._event_rows:
            layout.addRow(title, widget)
        layout.addRow(self.set_button)
        layout.addRow(self.message)
        self._layout = layout
        self.setEnabled(False)

    def _show_fields(self) -> None:
        role = self.role.currentData() or ""
        for _, widget in self._stream_rows:
            self._layout.setRowVisible(widget, role in STREAM_TYPES)
        for _, widget in self._event_rows:
            self._layout.setRowVisible(widget, role == "events")

    def show_store(self, store: str, role, decodes, channels=()) -> None:
        """Show a store and its role (a ``StreamStore``, an
        ``EventStore`` or None), with the decodings of the format and
        the channels a reference can name."""
        self.setEnabled(bool(store))
        self.store = store
        self.title.setText(f"<b>{store}</b>" if store else "Select a store.")
        self.message.setText("")
        self.decode.clear()
        self.decode.addItems(list(decodes))
        self.reference.clear()
        self.reference.addItems([""] + sorted(set(channels)))
        self.previous_box = getattr(role, "box", "")
        self.box.setText(self.previous_box)
        if role is None:
            kind = ""
        elif hasattr(role, "decode"):
            kind = "events"
            self.events.setText(role.events)
            self.decode.setCurrentText(role.decode)
            self.invert.setChecked(role.invert)
            self.names.setText(_names_text(role.names))
        else:
            kind = role.type
            self.channel.setText(role.channel)
            self.reference.setCurrentText(role.reference)
            self.label.setText(role.label)
            self.store_channel.setValue(role.store_channel or 0)
        self.role.setCurrentIndex(max(self.role.findData(kind), 0))
        self._show_fields()

    def values(self) -> tuple:
        """``(role, values)`` of the form."""
        role = self.role.currentData() or ""
        box = self.box.text().strip()
        if role in STREAM_TYPES:
            return "stream", {
                "type": role, "box": box, "channel": self.channel.text().strip(),
                "reference": self.reference.currentText().strip(),
                "label": self.label.text().strip(),
                "store_channel": self.store_channel.value() or None,
            }
        if role == "events":
            return "events", {
                "box": box, "events": self.events.text().strip() or "events",
                "decode": self.decode.currentText(), "invert": self.invert.isChecked(),
                "names": _parse_names(self.names.text()),
            }
        return "", {"box": box}

    def _apply(self) -> None:
        try:
            role, values = self.values()
        except ValueError as e:
            self.message.setStyleSheet(error_style())
            self.message.setText(f"Names: {e}.")
            return
        self.message.setText("")
        self.applied.emit(self.store, role, self.previous_box, values)
        self.previous_box = values["box"]


class NamesForm(QtWidgets.QWidget):
    """The rules of the names: where each of subject, session, task and
    run comes from, with what they give for the selected source.

    Signals:
        ruleChanged(name, rule): A rule was changed; ``rule`` as
            ``NameRule.from_dict`` reads it.
        dotsChanged(bool): The clean-up of ``_`` and ``-`` was turned on
            or off.
    """

    ruleChanged = QtCore.Signal(str, dict)
    dotsChanged = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = {}
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        line = 0
        for name in NAME_FIELDS:
            source = QtWidgets.QComboBox()
            for key in ("value", "path", "notes", "start") + tuple(
                    n for n in NAME_FIELDS if n != name and n in RULE_TITLES):
                source.addItem(RULE_TITLES[key], key)
            text = QtWidgets.QLineEdit()
            field = QtWidgets.QLineEdit()
            field.setPlaceholderText("field, as Subject")
            result = QtWidgets.QLabel("")
            result.setWordWrap(True)
            row = {"source": source, "text": text, "field": field, "result": result}
            layout.addWidget(QtWidgets.QLabel(name.capitalize()), line, 0)
            layout.addWidget(source, line, 1)
            layout.addWidget(text, line, 2)
            layout.addWidget(field, line, 3)
            line += 1
            if name == "subject":
                row["split"] = QtWidgets.QLineEdit()
                row["split"].setPlaceholderText("split by, as _")
                row["boxes"] = QtWidgets.QLineEdit()
                row["boxes"].setPlaceholderText("boxes, as A, B, C, D")
                row["short_ids"] = QtWidgets.QCheckBox("Complete short IDs")
                row["short_ids"].setToolTip("046139_40 gives 046139 and 046140")
                layout.addWidget(row["split"], line, 1)
                layout.addWidget(row["boxes"], line, 2)
                layout.addWidget(row["short_ids"], line, 3)
                row["split"].editingFinished.connect(lambda name=name: self._emit(name))
                row["boxes"].editingFinished.connect(lambda name=name: self._emit(name))
                row["short_ids"].toggled.connect(lambda _, name=name: self._emit(name))
                line += 1
            layout.addWidget(result, line, 1, 1, 3)
            line += 1
            source.currentIndexChanged.connect(lambda _, name=name: self._source_changed(name))
            text.editingFinished.connect(lambda name=name: self._emit(name))
            field.editingFinished.connect(lambda name=name: self._emit(name))
            self.rows[name] = row
        self.dots = QtWidgets.QCheckBox("Turn _ and - into . (a name cannot hold _)")
        self.dots.toggled.connect(self.dotsChanged)
        layout.addWidget(self.dots, line, 0, 1, 4)
        layout.setColumnStretch(2, 1)

    def _source_changed(self, name: str) -> None:
        self._show_fields(name)
        self._emit(name)

    def _show_fields(self, name: str) -> None:
        row = self.rows[name]
        source = row["source"].currentData()
        row["text"].setPlaceholderText(RULE_TEXT.get(source, "pattern (optional)"))
        row["field"].setVisible(source == "notes")

    def rule(self, name: str) -> dict:
        """The rule of a name, as the form holds it."""
        row = self.rows[name]
        source = row["source"].currentData()
        text = row["text"].text().strip()
        rule = {"from": source}
        if source == "value":
            rule["value"] = text
        elif source == "start":
            rule["format"] = text
        elif text:
            rule["pattern"] = text
        if source == "notes":
            rule["field"] = row["field"].text().strip()
        if "split" in row:
            if row["split"].text():
                rule["split"] = row["split"].text()
            boxes = [b.strip() for b in row["boxes"].text().split(",") if b.strip()]
            if boxes:
                rule["boxes"] = boxes
            if row["short_ids"].isChecked():
                rule["short_ids"] = True
        return rule

    def _emit(self, name: str) -> None:
        self.ruleChanged.emit(name, self.rule(name))

    def show_rules(self, rules: dict, dots: bool) -> None:
        """Show the rules of a profile, without emitting a change."""
        for name, row in self.rows.items():
            rule = rules[name]
            widgets = [w for w in row.values() if isinstance(w, QtWidgets.QWidget)]
            for widget in widgets:
                widget.blockSignals(True)
            row["source"].setCurrentIndex(max(row["source"].findData(rule.source), 0))
            row["text"].setText(rule.value if rule.source == "value"
                                else rule.format if rule.source == "start" else rule.pattern)
            row["field"].setText(rule.field)
            if "split" in row:
                row["split"].setText(rule.split)
                row["boxes"].setText(", ".join(rule.boxes))
                row["short_ids"].setChecked(rule.short_ids)
            for widget in widgets:
                widget.blockSignals(False)
            self._show_fields(name)
        self.dots.blockSignals(True)
        self.dots.setChecked(dots)
        self.dots.blockSignals(False)

    def show_results(self, names: dict | None, problems: dict | None) -> None:
        """Show what the rules give for a source (``ImportSession.names_of``),
        or nothing."""
        for name, row in self.rows.items():
            if names is None:
                row["result"].setText("")
                continue
            if problems and name in problems:
                row["result"].setStyleSheet(error_style())
                row["result"].setText(problems[name])
                continue
            row["result"].setStyleSheet("")
            values = names.get(name, {})
            text = ", ".join(f"{box}: {v}" if box else v for box, v in values.items())
            row["result"].setText(f"→ {text}" if text else "")


class ImportWindow(QtWidgets.QMainWindow):
    """The Import tab: an import profile of a project, its plan, and the
    import.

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
        self._selected_store = ""
        # the index in the plan of each row of the table of the plan
        self._plan_keys: list = []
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
        toolbar.addSeparator()
        self.scan_action = toolbar.addAction("Scan", self.scan)
        self.scan_action.setToolTip("Read the headers of the sources: what stores they have, "
                                    "when they started, their fields")

        self.panes = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.panes.setChildrenCollapsible(False)
        for pane, title in ((self._source_pane(), "Source"), (self._stores_pane(), "Stores"),
                            (self._names_pane(), "Names")):
            box = QtWidgets.QGroupBox(title)
            box_layout = QtWidgets.QVBoxLayout(box)
            box_layout.setContentsMargins(4, 4, 4, 4)
            box_layout.addWidget(pane)
            self.panes.addWidget(box)
        self.panes.setSizes([300, 420, 280])

        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        right.addWidget(self._plan_pane())
        preview = QtWidgets.QWidget()
        preview_layout = QtWidgets.QVBoxLayout(preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_label = QtWidgets.QLabel("Select a row of a channel to see its recording.")
        self.preview_label.setWordWrap(True)
        self.trace = TraceView(gestures=False)
        preview_layout.addWidget(self.preview_label)
        preview_layout.addWidget(self.trace, 1)
        right.addWidget(preview)
        right.setSizes([560, 340])

        main = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        main.addWidget(self.panes)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        main.setSizes([520, 980])
        self.setCentralWidget(main)

        self.log = LogPane()
        dock = QtWidgets.QDockWidget("Log", self)
        dock.setObjectName("import log")
        dock.setWidget(self.log)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        self.resizeDocks([dock], [110], QtCore.Qt.Orientation.Vertical)
        self._update_actions()

    def _source_pane(self) -> QtWidgets.QWidget:
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        self.project_label = QtWidgets.QLabel("No project is open: open one, or make a new one.")
        self.project_label.setWordWrap(True)
        layout.addWidget(self.project_label)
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
        self.folder.setToolTip("The folder of the sources: the instrument storage, or a "
                               "folder of the project")
        self.folder.editingFinished.connect(
            lambda: self._change(lambda s: s.update(source_root=self.folder.text().strip())))
        browse = QtWidgets.QToolButton()
        browse.setText("…")
        browse.clicked.connect(self._choose_folder)
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        form.addRow("Folder", row)
        self.include = QtWidgets.QLineEdit()
        self.include.setPlaceholderText("every source; or patterns, as Rig1-*/*")
        self.include.editingFinished.connect(
            lambda: self._change(lambda s: s.update(include=self.include.text().split(","))))
        form.addRow("Include", self.include)
        self.copy_sources = QtWidgets.QCheckBox("Copy each source into sourcedata/ first")
        self.copy_sources.toggled.connect(
            lambda on: self._change(lambda s: s.update(copy_sources=on)))
        form.addRow("", self.copy_sources)
        layout.addLayout(form)
        self.sources_label = QtWidgets.QLabel("Not scanned yet.")
        layout.addWidget(self.sources_label)
        self.sources_model = FrameModel()
        self.sources_view = QtWidgets.QTableView()
        self.sources_view.setModel(self.sources_model)
        self.sources_view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.sources_view.selectionModel().selectionChanged.connect(lambda *_: self._show_names())
        self.sources_view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.sources_view.customContextMenuRequested.connect(self._sources_menu)
        layout.addWidget(self.sources_view, 1)
        return pane

    def _stores_pane(self) -> QtWidgets.QWidget:
        pane = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.stores_model = FrameModel()
        self.stores_view = QtWidgets.QTableView()
        self.stores_view.setModel(self.stores_model)
        self.stores_view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.stores_view.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.stores_view.selectionModel().selectionChanged.connect(lambda *_: self._store_selected())
        self.store_form = StoreForm()
        self.store_form.applied.connect(self._store_applied)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.store_form)
        pane.addWidget(self.stores_view)
        pane.addWidget(scroll)
        return pane

    def _names_pane(self) -> QtWidgets.QWidget:
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        self.names_form = NamesForm()
        self.names_form.ruleChanged.connect(
            lambda name, rule: self._change(lambda s: s.set_name_rule(name, rule)))
        self.names_form.dotsChanged.connect(
            lambda on: self._change(lambda s: s.update(dots=on)))
        self.names_message = QtWidgets.QLabel("Select a source to see the names it gets.")
        self.names_message.setWordWrap(True)
        layout.addWidget(self.names_form)
        layout.addWidget(self.names_message)
        layout.addStretch(1)
        return pane

    def _plan_pane(self) -> QtWidgets.QWidget:
        pane = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("<b>Plan</b>"))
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
        self.plan_view = QtWidgets.QTableView()
        self.plan_view.setModel(self.plan_model)
        self.plan_view.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.plan_view.setToolTip("Double-click a name, a label, a channel, a type, a reference "
                                  "or an events file to change it; * marks a change by hand")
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
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.preprocess_button = QtWidgets.QPushButton("Open in Preprocessing")
        self.preprocess_button.clicked.connect(
            lambda: self.preprocessRequested.emit(str(self.session.dataset.root)))
        for widget in (self.reimport_changed, self.overwrite):
            widget.toggled.connect(lambda _: self._update_actions())
            row.addWidget(widget)
        row.addStretch(1)
        row.addWidget(self.import_button)
        row.addWidget(self.cancel_button)
        row.addWidget(self.preprocess_button)
        layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.state = QtWidgets.QLabel("")
        self.state.setWordWrap(True)
        row.addWidget(self.progress)
        row.addWidget(self.state, 1)
        layout.addLayout(row)
        return pane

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
        self.project_label.setText(str(self.session.dataset.root))
        self.setWindowTitle(f"behapy: import {self.session.dataset.root}")
        self.preprocess_button.setEnabled(False)
        self._set_state("")
        self.show_profile()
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
        self.show_profile()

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

    def _change(self, edit) -> None:
        """Run an edit of the session, write the profile, and show it."""
        if self.session is None:
            return
        try:
            changed = edit(self.session)
        except (ValueError, KeyError, OSError) as e:
            self._set_state(str(e).strip("'\""), error=True)
            self.show_profile()
            return
        if changed:
            self._saved()
        self.show_profile()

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

    def _store_applied(self, store: str, role: str, previous_box: str, values: dict) -> None:
        self._change(lambda s: s.assign_store(store, role, previous_box, **values))

    # ------------------------------------------------------------------
    # Showing the profile, the scan and the plan

    def show_profile(self) -> None:
        """Show the profile, the sources, the stores and the plan."""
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
        self.copy_sources.blockSignals(True)
        self.copy_sources.setChecked(profile.copy_sources)
        self.copy_sources.blockSignals(False)
        self.names_form.show_rules(profile.names, profile.dots)
        self._show_sources()
        self._show_stores()
        self._show_names()
        self.show_plan()
        self._update_actions()

    def _show_sources(self) -> None:
        session = self.session
        table = session.sources_table()
        selected = self._selected_source()
        self.sources_model.set_frame(table if len(table) else None)
        if session.sources:
            problems = sum(1 for s in session.sources if s.problem)
            self.sources_label.setText(
                f"{len(session.sources)} sources in {session.source_root()}"
                + (f", {problems} that cannot be scanned" if problems else "") + ".")
        else:
            self.sources_label.setText(f"Not scanned yet: Scan reads {session.source_root()}.")
        if selected is not None and len(table):
            rows = table.index[table["source"] == selected]
            if len(rows):
                self.sources_view.selectRow(int(rows[0]))
        self.sources_view.resizeColumnsToContents()

    def _selected_source(self):
        rows = self.sources_view.selectionModel().selectedRows()
        frame = self.sources_model.frame()
        if not rows or "source" not in frame.columns:
            return None
        return frame["source"].iloc[rows[0].row()]

    def _show_stores(self) -> None:
        stores = self.session.stores()
        self.stores_model.set_frame(stores if len(stores) else None)
        self.stores_view.resizeColumnsToContents()
        if self._selected_store and self._selected_store in set(stores["store"]):
            selection = self.stores_view.selectionModel()
            selection.blockSignals(True)
            self.stores_view.selectRow(int(np.flatnonzero(stores["store"] == self._selected_store)[0]))
            selection.blockSignals(False)
        self._show_store_form()

    def _store_selected(self) -> None:
        rows = self.stores_view.selectionModel().selectedRows()
        frame = self.stores_model.frame()
        self._selected_store = frame["store"].iloc[rows[0].row()] if rows and len(frame) else ""
        self._show_store_form()

    def _show_store_form(self) -> None:
        if self.session is None:
            return
        profile = self.session.profile
        store = self._selected_store
        roles = [r for r in profile.streams + profile.events if r.store == store]
        role = roles[0] if roles else None
        box = getattr(role, "box", "")
        channels = [r.channel for r in profile.streams if r.box in (box, "") and r.channel]
        self.store_form.show_store(store, role, importer(profile.format).decodes, channels)

    def select_store(self, store: str) -> None:
        """Select a store in the table of stores (and show it in the form)."""
        frame = self.stores_model.frame()
        rows = np.flatnonzero(frame["store"] == store) if len(frame) else []
        if len(rows):
            self.stores_view.selectRow(int(rows[0]))

    def _show_names(self) -> None:
        source = self._selected_source() if self.session is not None else None
        if source is None:
            self.names_form.show_results(None, None)
            self.names_message.setText("Select a source to see the names it gets.")
            return
        names, problems = self.session.names_of(source)
        self.names_form.show_results(names, problems)
        self.names_message.setText(f"The names of {source}:")

    def show_plan(self) -> None:
        """Show the plan, its summary and its problems."""
        if self.session is None:
            return
        plan, status = self.session.plan
        shown = plan.assign(status=status)
        for i, edited in plan["edited"].items():
            for column in filter(None, edited.split(",")):
                if column in EDITABLE:
                    shown.loc[i, column] = f"{shown.loc[i, column]} *"
        wanted = self.filter_box.currentData()
        if wanted:
            shown = shown[status == wanted]
        selected = self.selected_rows()
        self._plan_keys = list(shown.index)
        shown = shown.loc[:, list(PLAN_SHOWN)].reset_index(drop=True)
        self.plan_model.set_frame(shown if len(shown) else None)
        self.plan_view.resizeColumnsToContents()
        self._select_rows(selected)
        counts = self.session.counts()
        sources = plan["source"].nunique() if len(plan) else 0
        if counts:
            self.summary.setText(
                f"{len(plan)} rows from {sources} sources: "
                + ", ".join(f"{counts[s]} {s}" for s in STATUSES if s in counts) + ".")
        else:
            self.summary.setText("No rows: scan the sources, and give their stores roles.")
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

    # ------------------------------------------------------------------
    # Edits of the plan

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
        source = self._selected_source()
        if source is None:
            return
        menu = QtWidgets.QMenu(self)
        menu.addAction("Leave the source out", lambda: self.skip_sources([source]))
        menu.addAction("Take the source back", lambda: self.skip_sources([source], False))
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
        for action in (self.new_profile_action, self.map_action, self.scan_action):
            action.setEnabled(open_ and not busy)
        self.undo_action.setEnabled(open_ and self.session.can_undo())
        self.redo_action.setEnabled(open_ and self.session.can_redo())
        self.profile_box.setEnabled(open_ and not busy)
        self.import_button.setEnabled(open_ and not busy)
        self.cancel_button.setEnabled(busy)
        if not open_:
            self.preprocess_button.setEnabled(False)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        logging.getLogger("behapy").removeHandler(self.log_handler)
        if self._own_pool is not None:
            self._own_pool.close()
        super().closeEvent(event)
