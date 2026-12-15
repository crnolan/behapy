"""The Events tab of the analysis window, and the recordings grid of its
Data pane.

The tab shows the events recipe at work: the session raster of every
recording after the steps (or after any one of them), the steps as cards
that say what each did, the types after the steps with where each came
from, the events per recording, and where every event of the events
files went. A step is edited beside a preview of what it does: what a
find step finds, with the delays from each source event, and what a keep
step keeps, with the data around the events kept and the others.

The window holds the recipe and makes the trail of its steps; the tab
draws them (``EventsTab.show_events``) and tells the window what was
asked through its ``owner``, the window.
"""

from __future__ import annotations

import html
import re
import warnings

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from behapy.dataset import RecordingId
from behapy.events import condition_table
from behapy.workbench import FindEvents, KeepEvents
from behapy.workbench.event_steps import (
    accounting,
    event_rows,
    find_preview,
    methods_text,
    raster_layers,
    step_changes,
)
from behapy.workbench.summaries import event_counts

from .raster import EventRaster, RectsItem, TicksItem, _TimeAxis, time_text
from .recipe_forms import STEP_FORMS, describe_step, names_text, recording_text
from .theme import colors, error_style, restyle
from .views import type_color
from .widgets import FrameModel

__all__ = [
    "EventsTab", "FindPreview", "KeepPreview", "RawTypesCard", "RecordingsGrid", "StepCard", "USE_EVENT_TYPES",
    "keep_summary", "type_colors",
]

LEVELS = list(RecordingId.LEVELS)
# the names of the steps in the "Add a step" menu
STEP_NAMES = {
    "FindEvents": "Find events around others…",
    "KeepEvents": "Keep events where… (time, number, a column, a delay)",
    "KeepEvents:during": "Events during another… (lp in the CS)",
    "EventEnds": "Ends of long events… (CS_off at the end of each CS)",
    "CombineTypes": "Combine types into a new one…",
    "Relabel": "Rename by a recording level…",
    "LeaveOutEvents": "Leave out by hand (pick events in the view)",
    "SelectTypes": "Keep some types…",
}
# the title of each kind of step on its card
STEP_TITLES = {
    "Relabel": "Rename by a recording level",
    "FindEvents": "Find events around others",
    "CombineTypes": "Combine types",
    "SelectTypes": "Keep types",
    "KeepEvents": "Keep events where…",
    "EventEnds": "Ends of long events",
    "LeaveOutEvents": "Leave out by hand",
}
# how a type came to be, for the "Made by" column
_ROLES = {
    "file": "events file", "renamed": "renamed", "found": "found", "others": "the others",
    "bin": "a delay bin", "combined": "combined", "kept": "kept", "ends": "ends", "made": "made",
}
# the most rows of the raster of a find preview
_MAX_ROWS = 2000
# what the card of the events files asks for while none of their types
# is checked
USE_EVENT_TYPES = "Check the event types to use"
# the raster draws the unchecked types of the events files (in grey) only
# when asked; from this many events of them, a warning says that drawing
# them may be slow. On ZQ004 (243 recordings), the 453,690 events of its
# three LED types add about 0.2 s to each draw of the raster, and the
# raster is drawn again with every change in the tab: this many add about
# 0.1 s, about when a delay starts to be felt
GREY_EVENTS_WARNING = 200_000


def type_colors(types) -> dict:
    """The colour of each type, by its place among ``types`` sorted, as
    the other views of the window colour them."""
    return {name: type_color(n) for n, name in enumerate(sorted(types))}


def swatch(color, size: int = 11) -> QtGui.QPixmap:
    """A square of a colour, for a type's name."""
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtGui.QColor(color))
    return pixmap


# the headers of the recordings grid: a level left out, and one kept
# (escaped: the tests read the sources with the default encoding, and
# that of Windows has no character for a byte of the first)
_BOXES = ("\u2610", "\u2611")


def _drop(widget: QtWidgets.QWidget) -> None:
    """Take a widget away now, and delete it later."""
    widget.hide()
    widget.setParent(None)
    widget.deleteLater()


def _colored(name: str, colors_of: dict) -> str:
    color = colors_of.get(name)
    text = html.escape(name)
    return f"<b style='color:{color}'>{text}</b>" if color else f"<b>{text}</b>"


def _grey(text: str) -> str:
    return f"<span style='color:gray'>{text}</span>"


def _n(n: int, word: str, plural: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else plural or word + 's'}"


class _Section(QtWidgets.QLabel):
    """A bold title with a grey note after it."""

    def __init__(self, title: str, note: str = ""):
        super().__init__(f"<b>{html.escape(title)}</b>&nbsp;&nbsp;{_grey(html.escape(note))}")
        self.setWordWrap(True)


# ----------------------------------------------------------------------
# The cards of the steps


class StepCard(QtWidgets.QFrame):
    """A step as a card: its number and kind, what it does, and what it
    changed."""

    def __init__(self, number: int, title: str, body: str, counts: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("stepcard")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self.set_current(False)
        self.title = QtWidgets.QLabel()
        self.body = QtWidgets.QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.counts = QtWidgets.QLabel()
        self.counts.setWordWrap(True)
        for label in (self.title, self.body, self.counts):
            label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(2)
        layout.addWidget(self.title)
        layout.addWidget(self.body)
        layout.addWidget(self.counts)
        self.set(number, title, body, counts)

    def set_current(self, current: bool) -> None:
        """Outline the card of the step chosen."""
        width, color = (2, "palette(highlight)") if current else (1, "palette(mid)")
        self.setStyleSheet(
            f"#stepcard {{ background: palette(base); border: {width}px solid {color}; border-radius: 4px; }}"
        )

    def set(self, number: int, title: str, body: str, counts: str = "", error: bool = False) -> None:
        prefix = f"{number}.&nbsp; " if number else ""
        self.title.setText(f"<b>{prefix}{html.escape(title)}</b>")
        self.body.setText(body)
        self.counts.setText(counts)
        self.counts.setStyleSheet(error_style() if error else "color: gray;")
        self.counts.setVisible(bool(counts))


class RawTypesCard(QtWidgets.QFrame):
    """The types of the events files, each checked unless it is left out,
    and buttons that check or uncheck them all. The types are opt-in:
    with no saved steps each comes unchecked, and while none is checked
    the note says to check those to use (``USE_EVENT_TYPES``).

    Signals:
        toggled(str, bool): A type was checked (True) or unchecked.
        all_toggled(bool): Every type was checked (True) or unchecked.
    """

    toggled = QtCore.Signal(str, bool)
    all_toggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.boxes: dict = {}
        self._n_recordings = 0
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(QtWidgets.QLabel("<b>Events files</b>"))
        self.grid = QtWidgets.QGridLayout()
        layout.addLayout(self.grid)
        # under the types, as under the table of the types of the ERTs
        self.all_button = QtWidgets.QPushButton("All")
        self.all_button.setToolTip("Check every event type of the events files")
        self.all_button.clicked.connect(lambda: self.all_toggled.emit(True))
        self.none_button = QtWidgets.QPushButton("None")
        self.none_button.setToolTip("Uncheck every event type: every event is left out")
        self.none_button.clicked.connect(lambda: self.all_toggled.emit(False))
        buttons = QtWidgets.QHBoxLayout()
        for button in (self.all_button, self.none_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self._show_note()

    def checked(self) -> list:
        """The types checked, sorted."""
        return [name for name, box in self.boxes.items() if box.isChecked()]

    def set_types(self, counts: dict, excluded: set, colors_of: dict, n_recordings: int) -> None:
        self._n_recordings = n_recordings
        if counts == getattr(self, "_counts", None):
            # the same types: their state and colour only
            for name, box in self.boxes.items():
                box.blockSignals(True)
                box.setChecked(name not in excluded)
                box.blockSignals(False)
                box.setIcon(QtGui.QIcon(swatch(colors_of.get(name, "#999999"))))
            self._show_note()
            return
        self._counts = dict(counts)
        for box in self.boxes.values():
            self.grid.removeWidget(box)
            _drop(box)
        self.boxes = {}
        for i, name in enumerate(sorted(counts)):
            box = QtWidgets.QCheckBox(f"{name}  {counts[name]:,}")
            box.setIcon(QtGui.QIcon(swatch(colors_of.get(name, "#999999"))))
            box.setChecked(name not in excluded)
            box.setToolTip(f"Check to use the {name} events; unchecked, every one of them is left out")
            box.toggled.connect(lambda kept, name=name: self.toggled.emit(name, kept))
            box.toggled.connect(lambda _: self._show_note())
            self.grid.addWidget(box, i // 2, i % 2)
            self.boxes[name] = box
        self._show_note()

    def _show_note(self) -> None:
        """The number of types and of those checked; while there are types
        and none is checked, what to do, not in grey."""
        n, k = len(self.boxes), len(self.checked())
        for button in (self.all_button, self.none_button):
            button.setEnabled(bool(n))
        hint = bool(n) and not k
        self.note.setStyleSheet("" if hint else "color: gray;")
        where = f"{_n(n, 'type')} in {_n(self._n_recordings, 'recording')}"
        if hint:
            self.note.setText(
                f"{USE_EVENT_TYPES}: none is checked, so every event is left out. {where}."
            )
        else:
            self.note.setText(
                f"{where}, {k:,} checked; a type unchecked is left out, with all its events"
            )


# ----------------------------------------------------------------------
# The recordings grid of the Data pane


class _CheckHeader(QtWidgets.QHeaderView):
    """A header whose sections are clicked to keep or leave out a value."""

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.setSectionsClickable(True)
        self.setHighlightSections(False)


class RecordingsGrid(QtWidgets.QWidget):
    """The recordings as a grid: a recording level down the side (the
    subjects), another across (the sessions), and in each cell the
    events of its recordings after the steps.

    A cell's check box keeps or leaves out its recordings, a header those
    of a value of its level; a value of another level is kept or left out
    with a box under the grid. A click on a cell draws its recording.

    Signals:
        levelToggled(str, str, bool): A value of a level was kept (True)
            or left out.
        recordingsToggled(object, bool): The recordings of a cell, a list
            of tuples of their names, were kept or left out.
        chosen(object): A recording, the tuple of its names, was clicked.
        levelsChanged: Another level was chosen for the rows or columns.
    """

    levelToggled = QtCore.Signal(str, str, bool)
    recordingsToggled = QtCore.Signal(object, bool)
    chosen = QtCore.Signal(object)
    levelsChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.keys: list = []
        self.cells: dict = {}
        self.row_values: list = []
        self.column_values: list = []
        self.excluded_levels: dict = {}
        self.excluded: set = set()
        self.rows_box = QtWidgets.QComboBox()
        self.columns_box = QtWidgets.QComboBox()
        for box in (self.rows_box, self.columns_box):
            box.currentIndexChanged.connect(self._levels_changed)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setVerticalHeader(_CheckHeader(QtCore.Qt.Orientation.Vertical, self.table))
        self.table.setHorizontalHeader(_CheckHeader(QtCore.Qt.Orientation.Horizontal, self.table))
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.horizontalHeader().setDefaultSectionSize(52)
        self.table.horizontalHeader().setMinimumSectionSize(36)
        self.table.verticalHeader().sectionClicked.connect(lambda i: self._header_clicked(0, i))
        self.table.horizontalHeader().sectionClicked.connect(lambda i: self._header_clicked(1, i))
        self.table.itemChanged.connect(self._cell_changed)
        self.table.currentCellChanged.connect(lambda r, c, *_: self._cell_clicked(r, c))
        self.table.cellClicked.connect(self._cell_clicked)
        self.table.setToolTip(
            "The events of each recording after the steps. Uncheck a cell to leave its recording "
            "out, click a header to leave out a whole subject or session: a recording left out "
            "goes with its events and its data. Click a cell to draw its recording."
        )
        self.others = QtWidgets.QHBoxLayout()
        self.other_boxes: list = []
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("<b>Recordings</b>"))
        top.addStretch(1)
        top.addWidget(QtWidgets.QLabel("rows"))
        top.addWidget(self.rows_box)
        top.addWidget(QtWidgets.QLabel("columns"))
        top.addWidget(self.columns_box)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(self.table, 1)
        layout.addLayout(self.others)

    # ------------------------------------------------------------------

    def varied(self) -> list:
        """The levels whose values differ among the recordings."""
        return [n for i, n in enumerate(LEVELS) if len({k[i] for k in self.keys}) > 1]

    def levels(self) -> tuple:
        """The levels of the rows and of the columns (None for none)."""
        return self.rows_box.currentData(), self.columns_box.currentData()

    def set_keys(self, keys) -> None:
        """The recordings of the derivative, as tuples of their names."""
        self.keys = [tuple(k) for k in keys]
        varied = self.varied() or ["subject"]
        rows, columns = self.levels()
        for box, default, current in (
            (self.rows_box, varied[0], rows),
            (self.columns_box, varied[1] if len(varied) > 1 else None, columns),
        ):
            box.blockSignals(True)
            box.clear()
            if box is self.columns_box:
                box.addItem("none", None)
            for name in varied:
                box.addItem(name, name)
            choice = current if current in varied else default
            box.setCurrentIndex(max(box.findData(choice), 0))
            box.blockSignals(False)

    def _levels_changed(self, *_) -> None:
        self.levelsChanged.emit()

    def order(self) -> list:
        """The recordings in the order of the grid: by the level of the
        rows, then of the columns, then the others."""
        rows, columns = self.levels()
        first = [LEVELS.index(n) for n in (rows, columns) if n is not None]
        rest = [i for i in range(len(LEVELS)) if i not in first]

        def key(k):
            return tuple(_natural(k[i]) for i in first + rest)

        return sorted(self.keys, key=key)

    def show_counts(self, counts: dict, excluded_levels: dict, excluded: set, notes: dict) -> None:
        """Fill the grid: ``counts`` of events per recording after the
        steps (None where a step fails), the values and the recordings
        left out, and a note per recording (rejected data, events
        picked) that marks its cell."""
        self.excluded_levels = {k: set(v) for k, v in excluded_levels.items()}
        self.excluded = {tuple(k) for k in excluded}
        rows, columns = self.levels()
        ri = LEVELS.index(rows) if rows else None
        ci = LEVELS.index(columns) if columns else None
        self.row_values = sorted({k[ri] for k in self.keys}, key=_natural) if ri is not None else [""]
        self.column_values = sorted({k[ci] for k in self.keys}, key=_natural) if ci is not None else [""]
        self.cells = {}
        for k in self.keys:
            cell = (k[ri] if ri is not None else "", k[ci] if ci is not None else "")
            self.cells.setdefault(cell, []).append(k)
        table = self.table
        table.blockSignals(True)
        table.clear()
        table.setRowCount(len(self.row_values))
        table.setColumnCount(len(self.column_values))
        for j, value in enumerate(self.column_values):
            out = columns is not None and value in self.excluded_levels.get(columns, set())
            table.setHorizontalHeaderItem(j, QtWidgets.QTableWidgetItem(f"{_BOXES[not out]} {value}"))
        for i, value in enumerate(self.row_values):
            out = rows is not None and value in self.excluded_levels.get(rows, set())
            table.setVerticalHeaderItem(i, QtWidgets.QTableWidgetItem(f"{_BOXES[not out]} {value}"))
        warn = QtGui.QColor(colors().warning)
        for i, rv in enumerate(self.row_values):
            for j, cv in enumerate(self.column_values):
                keys = self.cells.get((rv, cv), [])
                item = QtWidgets.QTableWidgetItem()
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                if not keys:
                    item.setFlags(QtCore.Qt.ItemFlag.NoItemFlags)
                    table.setItem(i, j, item)
                    continue
                item.setFlags(
                    QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
                    | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                )
                kept = [k for k in keys if not self._out(k)]
                state = (
                    QtCore.Qt.CheckState.Checked if len(kept) == len(keys)
                    else QtCore.Qt.CheckState.Unchecked if not kept
                    else QtCore.Qt.CheckState.PartiallyChecked
                )
                item.setCheckState(state)
                if kept:
                    values = [counts.get(k) for k in kept]
                    item.setText("?" if any(v is None for v in values) else f"{sum(values):,}")
                else:
                    item.setText("out")
                    item.setForeground(QtGui.QBrush(QtGui.QColor(*colors().foreground)))
                marks = [notes[k] for k in keys if notes.get(k)]
                tip = "\n".join(recording_text(k) for k in keys)
                if marks:
                    item.setForeground(QtGui.QBrush(warn))
                    tip += "\n" + "\n".join(marks)
                item.setToolTip(tip)
                table.setItem(i, j, item)
        table.resizeColumnsToContents()
        table.blockSignals(False)
        # the values of the other levels
        for box in self.other_boxes:
            self.others.removeWidget(box)
            _drop(box)
        self.other_boxes = []
        for name in self.varied():
            if name in (rows, columns):
                continue
            index = LEVELS.index(name)
            label = QtWidgets.QLabel(f"{name}:")
            self.others.addWidget(label)
            self.other_boxes.append(label)
            for value in sorted({k[index] for k in self.keys}, key=_natural):
                box = QtWidgets.QCheckBox(value)
                box.setChecked(value not in self.excluded_levels.get(name, set()))
                box.toggled.connect(lambda kept, n=name, v=value: self.levelToggled.emit(n, v, kept))
                self.others.addWidget(box)
                self.other_boxes.append(box)
        if self.other_boxes:
            stretch = QtWidgets.QWidget()
            stretch.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
            self.others.addWidget(stretch)
            self.other_boxes.append(stretch)
        height = table.horizontalHeader().height() + 22 * min(len(self.row_values), 10) + 6
        table.setMinimumHeight(min(height, 260))

    def _out(self, key) -> bool:
        if key in self.excluded:
            return True
        return any(key[LEVELS.index(n)] in values for n, values in self.excluded_levels.items())

    def _header_clicked(self, axis: int, index: int) -> None:
        level = self.levels()[axis]
        if level is None:
            return
        values = self.row_values if axis == 0 else self.column_values
        value = values[index]
        out = value in self.excluded_levels.get(level, set())
        self.levelToggled.emit(level, value, out)

    def _cell_changed(self, item) -> None:
        keys = self.cells.get((self.row_values[item.row()], self.column_values[item.column()]), [])
        if keys:
            kept = item.checkState() != QtCore.Qt.CheckState.Unchecked
            self.recordingsToggled.emit(keys, kept)

    def _cell_clicked(self, row: int, column: int) -> None:
        if row < 0 or column < 0 or row >= len(self.row_values) or column >= len(self.column_values):
            return
        keys = self.cells.get((self.row_values[row], self.column_values[column]), [])
        if keys:
            self.chosen.emit(keys[0])

    def select(self, key) -> None:
        """Select the cell of a recording."""
        rows, columns = self.levels()
        if key is None:
            return
        key = tuple(key)
        rv = key[LEVELS.index(rows)] if rows else ""
        cv = key[LEVELS.index(columns)] if columns else ""
        if rv in self.row_values and cv in self.column_values:
            self.table.blockSignals(True)
            self.table.setCurrentCell(self.row_values.index(rv), self.column_values.index(cv))
            self.table.blockSignals(False)


def _natural(value: str):
    """Sort "2" before "10", and text as text."""
    return (0, int(value), "") if str(value).isdigit() else (1, 0, str(value))


# ----------------------------------------------------------------------
# The previews of the steps


def _plot(widget: pg.GraphicsLayoutWidget, row: int, col: int, **kwargs) -> pg.PlotItem:
    # without a context menu from the start: each menu holds combo boxes,
    # each of which takes a precise timer on Windows, and past the few a
    # process may have, Qt warns of each it makes coarse
    plot = widget.addPlot(row=row, col=col, enableMenu=False, **kwargs)
    plot.hideButtons()
    return plot


class FindPreview(QtWidgets.QWidget):
    """What a find step finds.

    Top: one recording, a line from each source event to the event it
    finds, its time "within" shaded. Below: every source event of every
    recording as a row, sorted by the delay to the next reference event
    (since the last, backward), with the events around it; the delays as
    a histogram; and the share of the source events that found one, per
    recording.

    Signals:
        toleranceDragged(float): The line of "within" was dragged.
    """

    toleranceDragged = QtCore.Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.widget = pg.GraphicsLayoutWidget()
        self.one = _plot(self.widget, 0, 0, colspan=2, axisItems={"bottom": _TimeAxis("bottom")})
        self.one.setLabel("bottom", "time in the session (min:s)")
        self.one.getViewBox().setMouseEnabled(y=False)
        self.one.getViewBox().invertY(True)
        self.one.getAxis("left").setStyle(tickLength=0)
        self.rows_plot = _plot(self.widget, 1, 0, rowspan=2)
        self.rows_plot.getViewBox().invertY(True)
        self.hist = _plot(self.widget, 1, 1)
        self.share = _plot(self.widget, 2, 1)
        self.widget.ci.layout.setRowStretchFactor(0, 2)
        self.widget.ci.layout.setRowStretchFactor(1, 3)
        self.widget.ci.layout.setRowStretchFactor(2, 3)
        self.widget.ci.layout.setColumnStretchFactor(0, 3)
        self.widget.ci.layout.setColumnStretchFactor(1, 2)
        self.line = pg.InfiniteLine(angle=90, movable=True)
        self.line.sigPositionChangeFinished.connect(lambda line: self.toleranceDragged.emit(float(line.value())))
        self.items: list = []
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.widget)
        self.summary: dict = {}
        restyle(self.widget)

    def _clear(self) -> None:
        for plot in (self.one, self.rows_plot, self.hist, self.share):
            plot.clear()
        self.items = []

    def set_preview(self, before, after, step: FindEvents, colors_of: dict, recording=None,
                    short=recording_text, preview: dict | None = None) -> dict:
        """Draw what ``step`` finds in ``before`` (giving ``after``, or None
        when it fails), with its ``find_preview`` when it was made already;
        returns the numbers it shows."""
        restyle(self.widget)
        self._clear()
        if preview is None:
            preview = find_preview(before, after, step)
        sources, pairs, share = preview["sources"], preview["pairs"], preview["share"]
        source, reference = names_text(step.source), names_text(step.reference)
        found_name = step.concatenate_as or (step.labels[0] if step.labels else "found")
        found_color = colors_of.get(found_name, colors().ink)
        sign = 1.0 if step.direction == "forward" else -1.0
        # one recording: the lanes of the types it reads
        lane_types = list(dict.fromkeys([*step.reference, *step.source, *step.reject]))
        lanes = {name: k for k, name in enumerate(lane_types)}
        if recording is None or recording not in set(sources["recording"]):
            recording = sources["recording"].iloc[0] if len(sources) else None
        ink = colors().ink
        if recording is not None:
            mine = before
            try:
                mine = before.xs(tuple(recording), level=LEVELS, drop_level=False)
            except KeyError:
                mine = before.iloc[:0]
            ids = mine.index.get_level_values("event_id")
            seconds = np.asarray(mine.index.get_level_values("onset").total_seconds())
            if step.tolerance is not None:
                own = sources.loc[sources["recording"] == recording, "onset"].to_numpy()
                a = own if sign > 0 else own - step.tolerance
                band = RectsItem(QtGui.QBrush(_alpha(found_color, 0.14)))
                band.set_rects(a, a + step.tolerance, np.full(len(a), -0.45),
                               np.full(len(a), len(lane_types) - 0.55))
                self.one.addItem(band)
            for name, k in lanes.items():
                item = TicksItem(colors_of.get(name, ink), 1.4)
                at = np.asarray(ids == name)
                item.set_ticks(seconds[at], np.full(at.sum(), k - 0.35), np.full(at.sum(), k + 0.35))
                self.one.addItem(item)
            mine_pairs = pairs.loc[pairs["recording"] == recording]
            if len(mine_pairs):
                src_lane = lanes[step.source[0]]
                ref_lane = lanes[step.reference[0]]
                x = np.column_stack([mine_pairs["source_onset"], mine_pairs["reference_onset"]]).ravel()
                y = np.tile([src_lane, ref_lane], len(mine_pairs)).astype(float)
                self.one.plot(x, y, connect="pairs", pen=pg.mkPen(found_color, width=1.6))
            self.one.getAxis("left").setTicks([[(k, n) for n, k in lanes.items()], []])
            self.one.setTitle(f"{short(recording)}: a line from each {source} to the {reference} it finds")
            self.one.setYRange(-0.6, len(lane_types) - 0.4, padding=0)
            if len(seconds):
                self.one.setXRange(0, float(seconds.max()), padding=0.01)
        # every source event, sorted by its delay
        order = np.argsort(sources["delay"].fillna(np.inf).to_numpy(), kind="stable")
        if len(order) > _MAX_ROWS:
            order = order[np.linspace(0, len(order) - 1, _MAX_ROWS).astype(int)]
        rows = sources.iloc[order]
        span = max(10.0, 3 * (step.tolerance or 3.0))
        window = (-0.25 * span, span) if sign > 0 else (-span, 0.25 * span)
        self._rows(before, rows, lane_types, colors_of, window)
        matched = rows["matched"].to_numpy()
        delay = rows["delay"].to_numpy() * sign
        ok = matched & np.isfinite(delay)
        found = TicksItem(found_color, 2.0)
        r = np.flatnonzero(ok).astype(float)
        found.set_ticks(delay[ok], r - 0.5, r + 0.5)
        self.rows_plot.addItem(found)
        if step.tolerance is not None:
            self.line.setValue(sign * step.tolerance)
            self.line.setPen(pg.mkPen(ink, width=1, style=QtCore.Qt.PenStyle.DashLine))
            self.rows_plot.addItem(self.line)
        self.rows_plot.setLabel("bottom", f"time from the {source} (s)")
        self.rows_plot.setLabel("left", f"{source} events, sorted by the delay to the "
                                        f"{'next' if sign > 0 else 'last'} {reference}")
        self.rows_plot.setXRange(*window, padding=0)
        self.rows_plot.setYRange(0, max(len(rows), 1), padding=0)
        # the delays
        delays = sources["delay"].dropna().to_numpy()
        if len(delays):
            top = np.nanpercentile(delays, 98) if len(delays) > 10 else delays.max()
            top = max(top, step.tolerance or 0.0, 1e-3) * 1.05
            edges = np.linspace(0, top, 41)
            counts, _ = np.histogram(np.clip(delays, 0, top), edges)
            mids = (edges[:-1] + edges[1:]) / 2
            within = mids <= (step.tolerance if step.tolerance is not None else np.inf)
            width = edges[1] - edges[0]
            for mask, color in ((within, found_color), (~within, _alpha(ink, 0.35))):
                if mask.any():
                    self.hist.addItem(pg.BarGraphItem(x=mids[mask], height=counts[mask], width=width,
                                                      brush=color, pen=pg.mkPen(None)))
            if step.tolerance is not None:
                self.hist.addItem(pg.InfiniteLine(step.tolerance, angle=90,
                                                  pen=pg.mkPen(ink, style=QtCore.Qt.PenStyle.DashLine)))
        self.hist.setTitle(f"Delay from each {source} to the {'next' if sign > 0 else 'last'} {reference}")
        self.hist.setLabel("bottom", "s")
        # the share found per recording
        values = share.to_numpy() * 100 if len(share) else np.zeros(0)
        low = np.zeros(len(values), dtype=bool)
        if len(values) > 3:
            low = values < np.median(values) - 10
        x = np.arange(len(values))
        for mask, color in ((~low, _alpha(ink, 0.35)), (low, colors().warning)):
            if mask.any():
                self.share.addItem(pg.BarGraphItem(x=x[mask], height=values[mask], width=0.8, brush=color,
                                                   pen=pg.mkPen(None)))
        self.share.setTitle(f"{source} that found a {reference}, per recording (%)")
        self.share.setYRange(max(0.0, (values.min() - 10) if len(values) else 0.0), 100, padding=0.02)
        self.share.getAxis("bottom").setTicks([[], []])
        n_sources = len(sources)
        n_found = int(sources["matched"].sum())
        n_others = len(preview["others"]) if preview["others"] is not None else None
        self.summary = {
            "sources": n_sources, "found": n_found, "others": n_others,
            "low": [(share.index[i], values[i]) for i in np.flatnonzero(low)],
            "beyond": int(np.sum(delays > step.tolerance)) if step.tolerance is not None and len(delays) else 0,
        }
        return self.summary

    def _rows(self, before, rows, types, colors_of, window) -> None:
        """The events of ``types`` around each source event of ``rows``,
        as ticks in its row."""
        ids = before.index.get_level_values("event_id")
        seconds = np.asarray(before.index.get_level_values("onset").total_seconds())
        recs = before.index.droplevel([n for n in before.index.names if n not in LEVELS]).reorder_levels(LEVELS)
        keys = pd.MultiIndex.from_tuples(list(rows["recording"]), names=LEVELS) if len(rows) else None
        if keys is None:
            return
        # the recordings of the rows, as numbers shared with the events
        uniq = pd.MultiIndex.from_tuples(list(dict.fromkeys(rows["recording"])), names=LEVELS)
        event_code = uniq.get_indexer(recs)
        row_code = uniq.get_indexer(keys)
        src = rows["onset"].to_numpy()
        for name in reversed(types):
            at = np.flatnonzero((np.asarray(ids == name)) & (event_code >= 0))
            if not len(at):
                continue
            xs, ys = [], []
            for code in np.unique(row_code):
                mine = at[event_code[at] == code]
                if not len(mine):
                    continue
                times = np.sort(seconds[mine])
                r = np.flatnonzero(row_code == code)
                lo = np.searchsorted(times, src[r] + window[0])
                hi = np.searchsorted(times, src[r] + window[1], "right")
                n = hi - lo
                if not n.sum():
                    continue
                rep = np.repeat(np.arange(len(r)), n)
                offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
                xs.append(times[lo[rep] + offsets] - src[r][rep])
                ys.append(r[rep].astype(float))
            if xs:
                x, y = np.concatenate(xs), np.concatenate(ys)
                item = TicksItem(_alpha(colors_of.get(name, colors().ink), 0.75), 1.0)
                item.set_ticks(x, y - 0.5, y + 0.5)
                self.rows_plot.addItem(item)


def _alpha(color, alpha: float) -> QtGui.QColor:
    c = QtGui.QColor(color)
    c.setAlphaF(alpha)
    return c


# the most events of a group whose data a keep preview reads, and the
# most points of a group it draws
_MAX_GROUP = 20000
_MAX_POINTS = 3000


def _spread(idx: np.ndarray, most: int) -> np.ndarray:
    """At most ``most`` of ``idx``, evenly spread."""
    if len(idx) <= most:
        return idx
    return idx[np.linspace(0, len(idx) - 1, most).astype(int)]


def keep_summary(before: pd.DataFrame, step: KeepEvents, data: dict | None, fs: float | None,
                 window=(-2.0, 5.0), response=(0.0, 2.0)) -> dict:
    """What a keep preview draws, made where it may take a while (in a
    thread): the events of the step's types that it keeps and the others,
    and with the traces of the recordings (``data``, None while they are
    read), the rows of data around them, the mean of each group and the
    response by what the condition reads.

    Raises:
        ValueError: The condition does not read.
    """
    table = condition_table(before, step.types, step.where)
    meets = table["meets"].to_numpy(dtype=bool)
    variables = [c for c in table.columns if c != "meets"]
    variable = variables[0] if variables else None
    out = {"kept": int(meets.sum()), "others": int((~meets).sum()), "variable": variable, "heat": None}
    if data is None or fs is None or not len(table):
        return out
    values = table[variable] if variable is not None else pd.Series(np.zeros(len(table)))
    numeric = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    events = before[np.asarray(before.index.get_level_values("event_id").isin(step.types))]
    # kept first, each group by the value the condition reads
    order = np.lexsort((np.nan_to_num(numeric, nan=np.inf), ~meets))
    sample = _spread(order, _MAX_ROWS)
    out["heat"] = event_rows(data, fs, events.iloc[sample], window)
    out["boundary"] = int(meets[sample].sum())
    out["time"] = np.arange(out["heat"].shape[1]) / fs + window[0]
    at = (out["time"] >= response[0]) & (out["time"] <= response[1])
    out["groups"] = {}
    for name, mask in (("kept", meets), ("others", ~meets)):
        idx = _spread(np.flatnonzero(mask), _MAX_GROUP)
        if not len(idx):
            continue
        rows = event_rows(data, fs, events.iloc[idx], window)
        # a column or a row of NaN gives NaN, quietly
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(rows, axis=0)
            sem = np.nanstd(rows, axis=0) / np.sqrt(np.maximum(np.sum(np.isfinite(rows), axis=0), 1))
            level = np.nanmean(rows[:, at], axis=1) if at.any() else np.full(len(rows), np.nan)
        points = _spread(np.arange(len(idx)), _MAX_POINTS)
        out["groups"][name] = {"n": int(mask.sum()), "mean": mean, "sem": sem,
                               "x": numeric[idx][points], "level": level[points]}
    out["response"] = response
    out["window"] = window
    return out


class KeepPreview(QtWidgets.QWidget):
    """What a keep step keeps: the data around each event of its types,
    a row each, those kept above the others; the mean of each group; and
    the response by what the condition reads."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.widget = pg.GraphicsLayoutWidget()
        self.heat = _plot(self.widget, 0, 0, rowspan=2)
        self.heat.getViewBox().invertY(True)
        self.means = _plot(self.widget, 0, 1)
        self.by = _plot(self.widget, 1, 1)
        self.widget.ci.layout.setColumnStretchFactor(0, 3)
        self.widget.ci.layout.setColumnStretchFactor(1, 2)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.note)
        layout.addWidget(self.widget, 1)
        restyle(self.widget)

    def set_preview(self, step: KeepEvents, summary: dict, colors_of: dict) -> dict:
        """Draw a ``keep_summary`` of ``step``."""
        restyle(self.widget)
        for plot in (self.heat, self.means, self.by):
            plot.clear()
        kept_name = step.name or names_text(step.types)
        other_name = step.others or ("the others, left out" if not step.keep else "the others")
        counts = f"{summary['kept']:,} {kept_name} kept, {summary['others']:,} {other_name}."
        heat = summary["heat"]
        if heat is None:
            self.note.setText(f"{counts} Reading the data…")
            return summary
        ink = colors().ink
        window = summary["window"]
        if len(heat):
            finite = heat[np.isfinite(heat)]
            lo, hi = np.percentile(finite, [2, 98]) if len(finite) else (0.0, 1.0)
            image = pg.ImageItem(np.nan_to_num(heat, nan=lo).T)
            image.setLookupTable(pg.colormap.get("CET-D1").getLookupTable(nPts=256))
            image.setLevels((lo, hi))
            image.setRect(QtCore.QRectF(window[0], 0, window[1] - window[0], len(heat)))
            self.heat.addItem(image)
            self.heat.addItem(pg.InfiniteLine(summary["boundary"], angle=0, pen=pg.mkPen(ink, width=1.5)))
            self.heat.addItem(pg.InfiniteLine(0, angle=90, pen=pg.mkPen(
                ink, width=1, style=QtCore.Qt.PenStyle.DashLine)))
            self.heat.setYRange(0, len(heat), padding=0)
            self.heat.setXRange(*window, padding=0)
        self.heat.setLabel("bottom", "time from the event (s)")
        shown = f", {len(heat):,} of them" if len(heat) < summary["kept"] + summary["others"] else ""
        self.heat.setTitle(f"{kept_name} above the line, {other_name} below{shown}")
        time = summary["time"]
        kept_color = colors_of.get(step.name or step.types[0], ink)
        for name, label, color in (("kept", kept_name, kept_color), ("others", other_name, _alpha(ink, 0.6))):
            group = summary["groups"].get(name)
            if group is None:
                continue
            mean, sem = group["mean"], group["sem"]
            upper = pg.PlotCurveItem(time, mean + sem, pen=pg.mkPen(None))
            lower = pg.PlotCurveItem(time, mean - sem, pen=pg.mkPen(None))
            self.means.addItem(upper)
            self.means.addItem(lower)
            self.means.addItem(pg.FillBetweenItem(upper, lower, brush=_alpha(color, 0.25)))
            self.means.plot(time, mean, pen=pg.mkPen(color, width=2), name=f"{label} ({group['n']:,})")
            ok = np.isfinite(group["x"]) & np.isfinite(group["level"])
            if ok.any():
                x, y = group["x"][ok], group["level"][ok]
                brush = _alpha(color, 0.5) if name == "kept" else _alpha(ink, 0.3)
                values = np.unique(x)
                if len(values) <= 12:
                    # a few values (true or false, a number of responses): the
                    # points spread around each, and the mean ± SEM of each
                    gap = np.min(np.diff(values)) if len(values) > 1 else 1.0
                    jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(x)) * gap
                    self.by.addItem(pg.ScatterPlotItem(x + jitter, y, size=3, pen=None, brush=brush))
                    # the means over the points of both groups, ringed in
                    # the background so that they show on a cloud of points
                    for value in values:
                        at = y[x == value]
                        sem = np.std(at) / np.sqrt(len(at)) if len(at) > 1 else 0.0
                        bar = pg.ErrorBarItem(x=np.array([value]), y=np.array([at.mean()]),
                                              height=np.array([2 * sem]), beam=0.1 * gap,
                                              pen=pg.mkPen(colors().background, width=3))
                        mean = pg.ScatterPlotItem([value], [at.mean()], size=11, brush=color,
                                                  pen=pg.mkPen(colors().background, width=2))
                        for item in (bar, mean):
                            item.setZValue(10)
                            self.by.addItem(item)
                else:
                    self.by.addItem(pg.ScatterPlotItem(x, y, size=4, pen=None, brush=brush))
        self.means.setTitle("Mean ± SEM")
        self.means.setLabel("bottom", "time from the event (s)")
        variable = summary["variable"]
        if variable is not None:
            response = summary["response"]
            self.by.setLabel("bottom", variable)
            self.by.setTitle(f"Mean response {response[0]:g} to {response[1]:g} s, by {variable}")
        self.note.setText(counts)
        return summary


class StepEditor(QtWidgets.QWidget):
    """A step's form beside its preview, with what it does and its lines
    of the script.

    Signals:
        done: Done was clicked.
        cancelled: Cancel or Steps was clicked.
    """

    done = QtCore.Signal()
    cancelled = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.form = None
        self.kind = None
        self.index = None
        back = QtWidgets.QPushButton("◂ Steps")
        back.clicked.connect(self.cancelled.emit)
        self.title = QtWidgets.QLabel("")
        top = QtWidgets.QHBoxLayout()
        top.addWidget(back)
        top.addWidget(self.title, 1)
        self.form_box = QtWidgets.QVBoxLayout()
        self.error = QtWidgets.QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        self.help = QtWidgets.QLabel("")
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: gray;")
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.note_frame = QtWidgets.QFrame()
        self.note_frame.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        note_layout = QtWidgets.QVBoxLayout(self.note_frame)
        note_layout.addWidget(self.note)
        self.script = QtWidgets.QPlainTextEdit()
        self.script.setReadOnly(True)
        self.script.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.script.setMaximumHeight(130)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancelled.emit)
        self.done_button = QtWidgets.QPushButton("Done")
        self.done_button.setDefault(True)
        self.done_button.clicked.connect(self.done.emit)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.done_button)
        inner = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(inner)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addLayout(self.form_box)
        layout.addWidget(self.error)
        layout.addWidget(self.note_frame)
        layout.addWidget(self.help)
        layout.addWidget(QtWidgets.QLabel("In the script"))
        layout.addWidget(self.script)
        layout.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll, 1)
        outer.addLayout(buttons)

    def open(self, kind: str, step, types, index: int, number: int, *, columns=(), short=None) -> None:
        """Show the form of a step of ``kind`` (``step`` None for a new
        one), given the event types ``types``."""
        if self.form is not None:
            self.form_box.removeWidget(self.form)
            _drop(self.form)
        self.kind, self.index = kind, index
        if kind == "KeepEvents":
            self.form = STEP_FORMS[kind](step, types, columns=columns)
        elif kind == "LeaveOutEvents":
            self.form = STEP_FORMS[kind](step, types, short=short)
        else:
            self.form = STEP_FORMS[kind](step, types)
        self.form_box.addWidget(self.form)
        self.title.setText(f"<b>{number}. {html.escape(STEP_TITLES.get(kind, self.form.title))}</b>")
        self.help.setText(_HELP.get(kind, ""))
        self.error.setText("")
        self.note.setText("")
        self.note_frame.setVisible(False)
        self.script.setPlainText("")

    def value(self):
        """The step the form gives; ValueError or TypeError when it does
        not read."""
        return self.form.value()

    def show_result(self, error: str = "", note: str = "", script: str = "") -> None:
        self.error.setText(error)
        self.note.setText(note)
        self.note_frame.setVisible(bool(note))
        self.script.setPlainText(script)
        self.done_button.setEnabled(not error)


_HELP = {
    "FindEvents": (
        "<b>first … after it</b>: each source event finds the next reference event. <b>last … before "
        "it</b>: the one just before it. A source event finds one at most, and a reference event is "
        "found once: a second after the same source event is one of the others."
    ),
    "KeepEvents": (
        "The events that meet the condition are kept, under their type or a new one; the others "
        "are named or left out. 'Events during another' is a condition: during(\"CS\")."
    ),
    "EventEnds": "An event at the onset plus the duration of each event of these types.",
}


# ----------------------------------------------------------------------
# The tab


class EventsTab(QtWidgets.QWidget):
    """The Events tab: the raster of the sessions, the steps, the types
    after them, the events per recording and where the events go.

    Args:
        owner: The analysis window, which holds the recipe; the tab calls
            its ``edit_step``, ``finish_edit``, ``cancel_edit``,
            ``remove_step``, ``move_step``, ``set_type_kept``,
            ``leave_out_picks``, ``leave_out_stretches``,
            ``remove_stretch``, ``choose_recording`` and
            ``preview_step``.
    """

    def __init__(self, owner, parent=None):
        super().__init__(parent)
        self.owner = owner
        # what the tab shows: set by show_events
        self.derivative = None
        self.recipe = None
        self.trail = None
        self.origins: dict = {}
        self.colors_of: dict = {}
        self.layers = None
        self.order: list = []
        self.short = recording_text
        self.selection = None
        self._accounting_args = None
        self._accounting_done = None
        # the top bar
        self.show_box = QtWidgets.QComboBox()
        self.show_box.addItem("Whole sessions, a row per recording", "all")
        self.show_box.addItem("One recording", "one")
        self.show_box.currentIndexChanged.connect(lambda _: self._show_mode())
        self.after_box = QtWidgets.QComboBox()
        self.after_box.setToolTip("The events after which step the raster shows")
        self.after_box.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.after_box.currentIndexChanged.connect(lambda _: self.owner.redraw_raster())
        self.drag_box = QtWidgets.QComboBox()
        self.drag_box.addItem("pans the view", "pan")
        self.drag_box.addItem("picks events", "pick")
        self.drag_box.addItem("marks a stretch", "stretch")
        self.drag_box.setToolTip(
            "What a drag in the raster does. Shift and a drag pans in any case; Alt and a click "
            "picks the event under the pointer."
        )
        self.drag_box.currentIndexChanged.connect(self._drag_mode)
        self.type_bar = QtWidgets.QHBoxLayout()
        self.type_checks: dict = {}
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Show"))
        top.addWidget(self.show_box)
        top.addWidget(QtWidgets.QLabel("after"))
        top.addWidget(self.after_box)
        top.addWidget(QtWidgets.QLabel("Drag"))
        top.addWidget(self.drag_box)
        top.addStretch(1)
        self.type_bar.addWidget(QtWidgets.QLabel("Types shown:"))
        # in place of the checks while the steps give no type
        self.no_types = QtWidgets.QLabel(f"none. {USE_EVENT_TYPES} in Events files, on the right.")
        self.no_types.setStyleSheet("color: gray;")
        self.no_types.setVisible(False)
        self.type_bar.addWidget(self.no_types)
        self.type_bar.addStretch(1)
        # the types unchecked in Events files are not drawn unless asked: a
        # few can hold most of the events (the LEDs of a session); the box
        # keeps its state while the app is open, not in the recipes
        self.grey_box = QtWidgets.QCheckBox("Show the unchecked types in grey")
        self.grey_box.toggled.connect(lambda _: self.owner.redraw_raster())
        self.grey_warning = QtWidgets.QLabel("")
        self.grey_warning.setWordWrap(True)
        self.grey_warning.setVisible(False)
        grey_row = QtWidgets.QHBoxLayout()
        grey_row.addWidget(self.grey_box)
        grey_row.addWidget(self.grey_warning, 1)
        self.help = QtWidgets.QLabel("")
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: gray;")
        # what a drag selected
        self.selection_frame = QtWidgets.QFrame()
        self.selection_frame.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.selection_label = QtWidgets.QLabel("")
        self.selection_label.setWordWrap(True)
        self.reason = QtWidgets.QLineEdit()
        self.reason.setPlaceholderText("why, such as 'stuck lever'")
        self.leave_events_button = QtWidgets.QPushButton("Leave these events out")
        self.leave_events_button.setToolTip(
            "Adds them to a 'Leave out by hand' step. The data stays: right if the events were not real."
        )
        self.leave_events_button.clicked.connect(self._leave_events)
        self.leave_stretch_button = QtWidgets.QPushButton("Leave this stretch out, events and data")
        self.leave_stretch_button.setToolTip(
            "For the templates too: nothing in the stretch is fitted. Kept in the analysis and its "
            "script, not in the rejections of preprocessing."
        )
        self.leave_stretch_button.clicked.connect(self._leave_stretch)
        close = QtWidgets.QToolButton()
        close.setText("✕")
        close.clicked.connect(self.clear_selection)
        selection = QtWidgets.QGridLayout(self.selection_frame)
        selection.addWidget(self.selection_label, 0, 0, 1, 2)
        selection.addWidget(close, 0, 2)
        selection.addWidget(QtWidgets.QLabel("Reason"), 1, 0)
        selection.addWidget(self.reason, 1, 1, 1, 2)
        selection.addWidget(self.leave_events_button, 2, 0, 1, 3)
        selection.addWidget(self.leave_stretch_button, 3, 0, 1, 3)
        selection.setColumnStretch(1, 1)
        self.selection_frame.setVisible(False)
        # the views
        self.raster = EventRaster()
        self.raster.rowClicked.connect(lambda key, t: self.owner.choose_recording(key))
        self.raster.boxSelected.connect(self._box_selected)
        self.raster.eventPicked.connect(self._event_picked)
        self.find_preview = FindPreview()
        self.keep_preview = KeepPreview()
        raster_page = QtWidgets.QWidget()
        raster_layout = QtWidgets.QVBoxLayout(raster_page)
        raster_layout.setContentsMargins(0, 0, 0, 0)
        raster_layout.addLayout(top)
        raster_layout.addLayout(self.type_bar)
        raster_layout.addLayout(grey_row)
        raster_layout.addWidget(self.help)
        raster_layout.addWidget(self.raster, 1)
        self.center = QtWidgets.QStackedWidget()
        for widget in (raster_page, self.find_preview, self.keep_preview):
            self.center.addWidget(widget)
        self.center.currentChanged.connect(self._center_changed)
        # the steps
        self.types_card = RawTypesCard()
        self.types_card.toggled.connect(lambda name, kept: self.owner.set_type_kept(name, kept))
        self.types_card.all_toggled.connect(lambda kept: self.owner.keep_every_type(kept))
        self.step_list = QtWidgets.QListWidget()
        self.step_list.setSpacing(3)
        # the cards show the steps; the text of an item is under its card
        self.step_list.setStyleSheet(
            "QListWidget::item, QListWidget::item:selected { background: transparent; color: transparent; }"
        )
        self.step_list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.step_list.setToolTip("Click a step to see the events after it; double-click to edit it")
        self.step_list.itemDoubleClicked.connect(lambda _: self.owner.edit_step())
        self.step_list.currentRowChanged.connect(self._step_chosen)
        add = QtWidgets.QToolButton()
        add.setText("Add a step")
        add.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(add)
        for kind, text in STEP_NAMES.items():
            menu.addAction(text, lambda kind=kind: self.owner.edit_step(kind=kind))
        add.setMenu(menu)
        self.add_button = add
        buttons = QtWidgets.QHBoxLayout()
        for text, slot in (
            ("Edit", lambda: self.owner.edit_step()),
            ("Remove", lambda: self.owner.remove_step(self.step_list.currentRow())),
            ("Up", lambda: self.owner.move_step(self.step_list.currentRow(), -1)),
            ("Down", lambda: self.owner.move_step(self.step_list.currentRow(), 1)),
        ):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button)
        self.events_message = QtWidgets.QLabel("")
        self.events_message.setWordWrap(True)
        steps = QtWidgets.QWidget()
        steps_layout = QtWidgets.QVBoxLayout(steps)
        steps_layout.setContentsMargins(4, 0, 0, 0)
        steps_layout.addWidget(self.selection_frame)
        steps_layout.addWidget(_Section("Steps", "double-click one to edit it beside a preview"))
        steps_layout.addWidget(self.types_card)
        steps_layout.addWidget(self.step_list, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(add)
        row.addStretch(1)
        steps_layout.addLayout(row)
        steps_layout.addLayout(buttons)
        steps_layout.addWidget(self.events_message)
        # the stretches left out
        self.stretch_table = QtWidgets.QTableWidget(0, 4)
        self.stretch_table.setHorizontalHeaderLabels(["Recording", "From", "To", "Reason"])
        self.stretch_table.verticalHeader().setVisible(False)
        self.stretch_table.horizontalHeader().setStretchLastSection(True)
        self.stretch_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stretch_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.stretch_table.setMaximumHeight(110)
        remove = QtWidgets.QPushButton("Remove")
        remove.clicked.connect(self._remove_stretches)
        self.stretch_box = QtWidgets.QWidget()
        stretch_layout = QtWidgets.QVBoxLayout(self.stretch_box)
        stretch_layout.setContentsMargins(0, 0, 0, 0)
        stretch_layout.addWidget(_Section("Stretches left out", "events and data, for this analysis only"))
        stretch_layout.addWidget(self.stretch_table)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(remove)
        row.addStretch(1)
        stretch_layout.addLayout(row)
        steps_layout.addWidget(self.stretch_box)
        self.editor = StepEditor()
        self.editor.done.connect(lambda: self.owner.finish_edit())
        self.editor.cancelled.connect(lambda: self.owner.cancel_edit())
        self.find_preview.toleranceDragged.connect(self._tolerance_dragged)
        self.side = QtWidgets.QStackedWidget()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(steps)
        self.side.addWidget(scroll)
        self.side.addWidget(self.editor)
        # the tables
        self.types_table = QtWidgets.QTableWidget(0, 7)
        self.types_table.setHorizontalHeaderLabels(
            ["Type", "Made by", "Events", "Per recording", "Recordings with none", "ERTs", "Templates"]
        )
        self.types_table.verticalHeader().setVisible(False)
        self.types_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.types_table.setAlternatingRowColors(True)
        self.types_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.counts_model = FrameModel()
        counts = QtWidgets.QTableView()
        counts.setModel(self.counts_model)
        counts.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        counts.setAlternatingRowColors(True)
        counts.verticalHeader().setVisible(False)
        self.counts_table = counts
        self.accounting_model = FrameModel(headers={"event_id": "type"})
        accounting_view = QtWidgets.QTableView()
        accounting_view.setModel(self.accounting_model)
        accounting_view.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        accounting_view.setAlternatingRowColors(True)
        accounting_view.verticalHeader().setVisible(False)
        self.accounting_view = accounting_view
        self.warnings = QtWidgets.QLabel("")
        self.warnings.setWordWrap(True)
        self.warnings.setStyleSheet(error_style(warning=True))
        self.methods = QtWidgets.QPlainTextEdit()
        self.methods.setReadOnly(True)
        self.methods.setMaximumHeight(110)
        copy = QtWidgets.QPushButton("Copy")
        copy.setToolTip("Copy the paragraph for the methods")
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.methods.toPlainText()))
        self.methods.setMaximumHeight(16777215)
        methods = QtWidgets.QWidget()
        methods_layout = QtWidgets.QVBoxLayout(methods)
        methods_layout.setContentsMargins(0, 0, 0, 0)
        methods_layout.addWidget(self.warnings)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("For the methods (a draft to check):"))
        row.addStretch(1)
        row.addWidget(copy)
        methods_layout.addLayout(row)
        methods_layout.addWidget(self.methods, 1)
        where = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        where.addWidget(accounting_view)
        where.addWidget(methods)
        where.setStretchFactor(0, 3)
        where.setStretchFactor(1, 2)
        # in place of the rows while the steps give no type
        self.types_hint = QtWidgets.QLabel(
            f"No event types after the steps. {USE_EVENT_TYPES} in Events files, on the right."
        )
        self.types_hint.setWordWrap(True)
        self.types_hint.setContentsMargins(6, 4, 6, 4)
        self.types_hint.setVisible(False)
        types_page = QtWidgets.QWidget()
        types_layout = QtWidgets.QVBoxLayout(types_page)
        types_layout.setContentsMargins(0, 0, 0, 0)
        types_layout.setSpacing(0)
        types_layout.addWidget(self.types_hint)
        types_layout.addWidget(self.types_table, 1)
        self.tables = QtWidgets.QTabWidget()
        self.tables.addTab(types_page, "Types after the steps")
        self.tables.addTab(counts, "Per recording")
        self.tables.addTab(where, "Where the events go")
        self.tables.currentChanged.connect(lambda _: self._fill_accounting())
        # the views and the tables on the left, the steps the whole height
        # on the right
        vertical = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        vertical.addWidget(self.center)
        vertical.addWidget(self.tables)
        vertical.setStretchFactor(0, 3)
        vertical.setStretchFactor(1, 1)
        vertical.setSizes([640, 170])
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(vertical)
        split.addWidget(self.side)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1000, 380])
        self.split = split
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(split, 1)

    # ------------------------------------------------------------------
    # What the tab shows

    def _center_changed(self, index: int) -> None:
        """A preview takes the whole height, and the side more width."""
        self.tables.setVisible(index == 0)
        sizes = self.split.sizes()
        total = sum(sizes)
        side = 380 if index == 0 else 500
        if total > side:
            self.split.setSizes([total - side, side])

    def set_rows(self, keys, levels, short) -> None:
        """The rows of the raster: ``keys`` in order, grouped by the first
        of ``levels``, labelled by ``short``."""
        self.order = [tuple(k) for k in keys]
        self.short = short
        y, y0, labels, groups, last = 0.0, [], [], [], object()
        group = LEVELS.index(levels[0]) if levels and levels[0] else None
        for i, key in enumerate(self.order):
            value = key[group] if group is not None else None
            if i and value != last:
                y += 0.45
            if i == 0 or value != last:
                groups.append(i)
            last = value
            y0.append(y)
            labels.append(short(key))
            y += 1.0
        self.raster.set_rows(self.order, y0, labels, groups)

    def set_steps(self, steps, trail, colors_of: dict) -> None:
        """The cards of the steps, with what each changed, and the choices
        of the "after" box."""
        current = self.step_list.currentRow()
        self.step_list.blockSignals(True)
        self.step_list.clear()
        for n, step in enumerate(steps, start=1):
            text = describe_step(step)
            item = QtWidgets.QListWidgetItem(text)
            body, counts, error = _card_text(step, n, trail, colors_of)
            card = StepCard(n, STEP_TITLES.get(type(step).__name__, ""), body, counts)
            card.set(n, STEP_TITLES.get(type(step).__name__, ""), body, counts, error=error)
            card.setMinimumWidth(10)
            item.setSizeHint(QtCore.QSize(10, card.sizeHint().height() + 4))
            self.step_list.addItem(item)
            self.step_list.setItemWidget(item, card)
        if 0 <= current < len(steps):
            self.step_list.setCurrentRow(current)
        self.step_list.blockSignals(False)
        for i in range(self.step_list.count()):
            self.step_list.itemWidget(self.step_list.item(i)).set_current(i == self.step_list.currentRow())
        after = self.after_box.currentData()
        self.after_box.blockSignals(True)
        self.after_box.clear()
        self.after_box.addItem("Before the steps (the events files)", 0)
        for n, step in enumerate(steps, start=1):
            title = STEP_TITLES.get(type(step).__name__, "")
            last = " (all steps)" if n == len(steps) else ""
            self.after_box.addItem(f"{n}. {title}{last}", n)
        keep = after if isinstance(after, int) and after <= len(steps) and after != self._last_after else len(steps)
        self.after_box.setCurrentIndex(max(self.after_box.findData(keep), 0))
        self._last_after = len(steps)
        self.after_box.blockSignals(False)
        self._fit_cards()

    _last_after = 0

    def _fit_cards(self) -> None:
        width = self.step_list.viewport().width() - 8
        for i in range(self.step_list.count()):
            item = self.step_list.item(i)
            card = self.step_list.itemWidget(item)
            if card is not None and width > 50:
                card.setFixedWidth(width)
                item.setSizeHint(QtCore.QSize(width, card.heightForWidth(width) if card.hasHeightForWidth()
                                              else card.sizeHint().height()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        QtCore.QTimer.singleShot(0, self, self._fit_cards)  # not once the tab is gone

    def after(self) -> int:
        """After which step the raster shows the events (0: before them)."""
        value = self.after_box.currentData()
        return value if isinstance(value, int) else 0

    def _step_chosen(self, row: int) -> None:
        for i in range(self.step_list.count()):
            card = self.step_list.itemWidget(self.step_list.item(i))
            if card is not None:
                card.set_current(i == row)
        if row >= 0 and self.after_box.findData(row + 1) >= 0:
            self.after_box.setCurrentIndex(self.after_box.findData(row + 1))

    def set_type_checks(self, types, colors_of: dict) -> None:
        """A check box for each type of the raster, to hide or show it."""
        hidden = {name for name, box in self.type_checks.items() if not box.isChecked()}
        for box in self.type_checks.values():
            self.type_bar.removeWidget(box)
            _drop(box)
        self.type_checks = {}
        for i, name in enumerate(types):
            box = QtWidgets.QCheckBox(name)
            box.setIcon(QtGui.QIcon(swatch(colors_of.get(name, "#999999"))))
            box.setChecked(name not in hidden)
            box.toggled.connect(lambda _: self.owner.redraw_raster())
            self.type_bar.insertWidget(1 + i, box)
            self.type_checks[name] = box

    def shown_types(self) -> set:
        return {name for name, box in self.type_checks.items() if box.isChecked()}

    def draw_raster(self, raw, shown, origins, rejected, recipe, left_out, colors_of, counts=None) -> None:
        """Draw the raster of the events ``shown``, and in grey the others
        of the events files of the types checked; those of the types
        unchecked (``recipe.exclude_types``) only with ``grey_box``
        checked, and otherwise not at all. ``counts`` are the numbers of
        events of each type of the events files, for the warning about
        drawing many (counted from ``raw`` when not given)."""
        unchecked = tuple(recipe.exclude_types) if recipe is not None else ()
        every = self.grey_box.isChecked()
        self.layers = raster_layers(
            self.order, self.raster.y0, raw, shown, origins, rejected=rejected, recipe=recipe,
            left_out=left_out, skip_types=() if every else unchecked,
        )
        types = [*sorted(self.layers.spans), *sorted(self.layers.ticks)]
        if [*self.type_checks] != types:
            self.set_type_checks(types, colors_of)
        self.no_types.setVisible(not types)
        self.raster.set_layers(self.layers, colors_of, shown=self.shown_types())
        if counts is None and unchecked:
            counts = raw.index.get_level_values("event_id").value_counts().to_dict()
        self._show_unchecked(unchecked, counts or {})
        lanes = sorted(self.layers.lanes, key=lambda n: self.layers.lanes[n][0])
        long = ", ".join(sorted(self.layers.spans))
        if not unchecked:
            grey = "Grey: left out by a step, a stretch or a recording."
        elif every:
            grey = "Grey: left out, by an unchecked type too."
        else:
            grey = "Grey: left out by a step, a stretch or a recording; the unchecked types are not drawn."
        self.help.setText(
            f"Lanes, top to bottom: {', '.join(lanes) or 'none'}"
            + (f"; {long} shaded behind" if long else "")
            + f". Hatched: data rejected. {grey} Click a row to draw it below."
        )
        self.help.setToolTip(
            "Grey: the events of the checked types that are gone after the steps shown (a step, a "
            "stretch of time or a recording left out took them), and the time left out. The types "
            "unchecked in Events files are drawn, in grey, only with 'Show the unchecked types "
            "in grey' checked. "
            "Click a row to draw its trace under the views; the wheel zooms in time, Shift and the "
            "wheel scrolls the rows, a double click shows everything; Alt and a click picks an event."
        )

    def _show_unchecked(self, unchecked, counts: dict) -> None:
        """The box of the unchecked types: what they hold, and with the box
        checked, a warning when they are many (``GREY_EVENTS_WARNING``)."""
        n_of = {name: int(counts.get(name, 0)) for name in unchecked}
        total = sum(n_of.values())
        biggest = sorted(n_of, key=lambda name: (-n_of[name], name))
        listed = ", ".join(f"{name} {n_of[name]:,}" for name in biggest[:3])
        if len(biggest) > 3:
            listed += f" and {_n(len(biggest) - 3, 'more type')}"
        self.grey_box.setEnabled(bool(unchecked))
        if unchecked:
            self.grey_box.setToolTip(
                f"Draw the events of the types unchecked in Events files too, in grey: {total:,} "
                f"events ({listed}). Off, they are not drawn, which keeps the raster quick when "
                "they are many."
            )
        else:
            self.grey_box.setToolTip("Every type of the events files is checked")
        many = bool(unchecked) and self.grey_box.isChecked() and total >= GREY_EVENTS_WARNING
        if many:
            self.grey_warning.setStyleSheet(error_style(warning=True))
            self.grey_warning.setText(f"{total:,} unchecked events ({listed}): drawing them may be slow")
        self.grey_warning.setVisible(many)

    def clear_raster(self) -> None:
        """Draw nothing: no derivative, or no steps run yet."""
        self.layers = None
        self.raster.clear()
        self.no_types.setVisible(False)
        self.grey_warning.setVisible(False)

    def set_stretches(self, stretches) -> None:
        self.stretch_table.setRowCount(len(stretches))
        for i, (rec, start, end, reason) in enumerate(stretches):
            values = ["every recording" if rec is None else self.short(rec), time_text(start, True),
                      time_text(end, True), reason]
            for j, value in enumerate(values):
                self.stretch_table.setItem(i, j, QtWidgets.QTableWidgetItem(value))
        self.stretch_table.resizeColumnsToContents()
        self.stretch_table.horizontalHeader().setStretchLastSection(True)
        self.stretch_box.setVisible(bool(stretches))

    def _remove_stretches(self) -> None:
        rows = sorted({i.row() for i in self.stretch_table.selectionModel().selectedRows()}, reverse=True)
        if rows:
            self.owner.remove_stretches(rows)

    def set_types_table(self, trail, origins, colors_of, n_recordings: int, traced, fitted,
                        counts: pd.DataFrame | None = None) -> None:
        """The types after the steps; ``counts`` are their ``event_counts``
        when they were made already."""
        last = trail.last if trail is not None else None
        table = self.types_table
        table.setRowCount(0)
        self.types_hint.setVisible(False)
        if last is None:
            return
        if counts is None:
            counts = event_counts(last)
        names = sorted(set(last.index.get_level_values("event_id")))
        self.types_hint.setVisible(not names)
        table.setRowCount(len(names))
        steps = getattr(trail, "steps", ())
        for i, name in enumerate(names):
            origin = origins.get(name)
            if origin is None or origin.step == 0:
                made = "events file"
            else:
                kind = STEP_TITLES.get(type(steps[origin.step - 1]).__name__, "") if origin.step <= len(steps) else ""
                made = f"{origin.step}. {kind}: {_ROLES.get(origin.role, origin.role)}"
                if origin.source:
                    made += f" ({origin.source})"
            column = counts[name] if name in counts else pd.Series(dtype=int)
            per = f"{int(column.min())} to {int(column.max())}" if len(column) else ""
            none = n_recordings - int((column > 0).sum())
            values = [name, made, f"{int(column.sum()):,}", per, str(none),
                      "✓" if traced is None or name in traced else "",
                      "✓" if fitted is None or name in fitted else ""]
            for j, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if j == 0:
                    item.setIcon(QtGui.QIcon(swatch(colors_of.get(name, "#999999"))))
                if j in (2, 3, 4):
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
                if j == 4 and none:
                    item.setForeground(QtGui.QBrush(QtGui.QColor(colors().warning)))
                table.setItem(i, j, item)
        table.resizeColumnsToContents()
        table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)

    def set_accounting(self, *args) -> None:
        """What "Where the events go" shows, made when its tab is shown:
        the arguments of ``accounting`` and of ``methods_text``."""
        self._accounting_args = args
        self._accounting_done = None
        self._fill_accounting()

    def _fill_accounting(self) -> None:
        if self.tables.currentIndex() != 2 or self._accounting_args is None:
            return
        if self._accounting_done is self._accounting_args:
            return
        derivative, recipe, trail, origins, rejected, traced, fitted = self._accounting_args
        self._accounting_done = self._accounting_args
        if derivative is None or trail is None or not trail.frames:
            self.accounting_model.set_frame(None)
            self.methods.setPlainText("")
            self.warnings.setText("")
            return
        table = accounting(derivative, recipe, trail, origins, rejected=rejected, traced=traced, fitted=fitted)
        headers = {"source": "made from", "step": "by step"}
        shown = table.drop(columns=["role"])
        shown.columns = [headers.get(c, c) for c in shown.columns]
        for column in shown.columns:
            values = shown[column]
            if values.dtype.kind == "f" and np.all(np.isnan(values) | (values == np.round(values))):
                shown[column] = values.astype("Int64")
            elif values.dtype == object:
                shown[column] = values.where(values.notna(), "")
        self.accounting_model.set_frame(shown)
        self.accounting_view.resizeColumnsToContents()
        self.methods.setPlainText(methods_text(derivative, recipe, trail, table))
        warnings = []
        if trail.last is not None and fitted is not None:
            after = set(trail.last.index.get_level_values("event_id"))
            unfitted = sorted(after - set(fitted))
            if unfitted:
                warnings.append(
                    f"The templates do not fit {names_text(unfitted)}: the response to "
                    f"{'its' if len(unfitted) == 1 else 'their'} events goes into the templates of "
                    "the events near them. Check them in the templates form, or leave their events out "
                    "with a stretch if that data should not count."
                )
        if trail.failed is not None:
            warnings.append(f"Step {trail.failed} fails: the counts after it are missing.")
        self.warnings.setText(" ".join(warnings))
        self.warnings.setVisible(bool(warnings))

    # ------------------------------------------------------------------
    # The raster's gestures

    def _show_mode(self) -> None:
        self.owner.redraw_raster(zoom=True)

    def focus(self, key) -> None:
        """Show the row of a recording, and with "One recording" only it."""
        self.raster.set_current(key)
        if key is None or tuple(key) not in self.order:
            return
        i = self.order.index(tuple(key))
        if self.show_box.currentData() == "one":
            self.raster.show_rows(i, i)

    def zoom_default(self) -> None:
        """Whole sessions, at most 40 rows from the chosen one."""
        if self.show_box.currentData() == "one" and self.raster.current is not None:
            self.focus(self.raster.current)
            return
        n = len(self.order)
        if n <= 40:
            self.raster.show_all()
        else:
            i = self.order.index(self.raster.current) if self.raster.current in self.order else 0
            first = max(0, min(i - 5, n - 40))
            self.raster.show_rows(first, first + 39)

    def _drag_mode(self, *_) -> None:
        self.raster.mode = self.drag_box.currentData()

    def _lanes_of(self, row: int, top: float, bottom: float) -> list:
        """The lanes of a row that ``top`` to ``bottom`` (in rows) covers."""
        y = self.raster.y0[row]
        return [name for name, (a, b) in self.layers.lanes.items() if y + b >= top and y + a <= bottom]

    def _box_selected(self, keys, start: float, end: float, top: float, bottom: float) -> None:
        if self.layers is None:
            return
        if self.raster.mode == "stretch":
            self.selection = {"keys": keys, "start": start, "end": end, "events": []}
        else:
            picked = []
            for key in keys:
                row = self.order.index(tuple(key))
                lanes = set(self._lanes_of(row, top, bottom))
                picked += self._events_in(key, start, end, lanes)
            self.selection = {"keys": keys, "start": start, "end": end, "events": picked}
        self._show_selection()

    def _event_picked(self, key, t: float, where: float) -> None:
        if self.layers is None:
            return
        lanes = [name for name, (a, b) in self.layers.lanes.items() if a - 0.05 <= where <= b + 0.05]
        if not lanes:
            return
        # the nearest event within five pixels
        (x0, x1) = self.raster.x_range()
        width = max(self.raster.widget.width(), 1)
        reach = 5 * (x1 - x0) / width
        events = self._events_in(key, t - reach, t + reach, set(lanes))
        if not events:
            return
        nearest = min(events, key=lambda e: abs(e[2] - t))
        self.selection = {"keys": [key], "start": nearest[2], "end": nearest[2], "events": [nearest]}
        self._show_selection()

    def _events_in(self, key, start, end, lanes) -> list:
        """The events shown in a recording from ``start`` to ``end`` whose
        lanes are among ``lanes``: ``(recording, type, onset)``."""
        shown = self.owner.raster_events()
        if shown is None or not len(shown):
            return []
        visible = self.shown_types()
        try:
            mine = shown.xs(tuple(key), level=LEVELS)
        except KeyError:
            return []
        seconds = np.asarray(mine.index.get_level_values("onset").total_seconds())
        ids = np.asarray(mine.index.get_level_values("event_id"))
        inside = (seconds >= start) & (seconds <= end)
        out = []
        for t, name in zip(seconds[inside], ids[inside]):
            if name in self.layers.lane_of and self.layers.lane_of[name] in lanes and name in visible:
                out.append((tuple(key), name, float(t)))
        return out

    def _show_selection(self) -> None:
        sel = self.selection
        keys = sel["keys"]
        where = self.short(keys[0]) if len(keys) == 1 else _n(len(keys), "recording")
        span = time_text(sel["start"], True) + (
            f" to {time_text(sel['end'], True)}" if sel["end"] > sel["start"] else "")
        events = sel["events"]
        if events:
            types = pd.Series([e[1] for e in events]).value_counts()
            what = ", ".join(f"{n:,} {name}" for name, n in types.items())
            text = f"<b>{what}</b> selected in {html.escape(where)}, {span}"
        else:
            text = f"<b>{html.escape(where)}</b>, {span}"
        self.selection_label.setText(text)
        self.leave_events_button.setEnabled(bool(events))
        self.leave_stretch_button.setEnabled(sel["end"] > sel["start"])
        self.selection_frame.setVisible(True)
        boxes = []
        for key in keys:
            if tuple(key) in self.order:
                y = self.raster.y0[self.order.index(tuple(key))]
                boxes.append((sel["start"], max(sel["end"], sel["start"]), y, y + 1.0))
        self.raster.set_marked(boxes)

    def clear_selection(self) -> None:
        self.selection = None
        self.selection_frame.setVisible(False)
        self.raster.set_marked([])

    def _leave_events(self) -> None:
        if self.selection and self.selection["events"]:
            self.owner.leave_out_picks(self.selection["events"], self.reason.text().strip())
            self.clear_selection()

    def _leave_stretch(self) -> None:
        sel = self.selection
        if sel and sel["end"] > sel["start"]:
            reason = self.reason.text().strip()
            self.owner.leave_out_stretches([(tuple(k), sel["start"], sel["end"], reason) for k in sel["keys"]])
            self.clear_selection()

    def _tolerance_dragged(self, value: float) -> None:
        form = self.editor.form
        if form is not None and hasattr(form, "tolerance"):
            form.within.setChecked(True)
            form.tolerance.setText(f"{abs(value):.2f}")

    def refresh_colors(self) -> None:
        self.raster.refresh_colors()
        self.grey_warning.setStyleSheet(error_style(warning=True))
        restyle(self.find_preview.widget)
        restyle(self.keep_preview.widget)


def _card_text(step, n: int, trail, colors_of: dict) -> tuple:
    """The body of a step's card, its counts line, and whether it fails."""
    body = _colored_description(step, colors_of)
    if trail is None:
        return body, "", False
    if trail.failed == n:
        return body, f"Fails: {trail.error}", True
    if trail.failed is not None and n > trail.failed:
        return body, "Not run: a step before it fails.", True
    changes = step_changes(trail, n)
    parts = [f"{'+' if d > 0 else '−'}{abs(d):,} {name}" for name, d in sorted(changes.items(), key=lambda x: -x[1])]
    text = ", ".join(parts) or "no change"
    if isinstance(step, FindEvents) and step.bins is None and step.concatenate_as:
        before = trail.after(n - 1)
        sources = int(before.index.get_level_values("event_id").isin(step.source).sum()) if before is not None else 0
        found = changes.get(step.concatenate_as, 0)
        if sources:
            text += f" · {100 * found / sources:.0f}% of {names_text(step.source)} matched"
    return body, text, False


def _colored_description(step, colors_of: dict) -> str:
    """``describe_step`` with the names of the types in their colours."""
    text = html.escape(describe_step(step))
    names = sorted({*colors_of}, key=len, reverse=True)
    if not names:
        return text
    pattern = re.compile(r"(?<![\w])(" + "|".join(re.escape(html.escape(n)) for n in names) + r")(?![\w])")
    return pattern.sub(lambda m: _colored(html.unescape(m.group(1)), colors_of), text)
