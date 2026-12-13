"""The forms of event extraction: the steps of an events recipe, and the
arguments of the event-related traces and of the templates.

Each form shows the values of a recipe of ``behapy.workbench`` as text
and gives them back; what the recipe refuses is shown by the window,
with the recipe's own message. The text forms:

- names: ``"mag, pel"``;
- a window: ``"-1, 2"``, or one per event type,
  ``"REWmag: -1, 2; pel: -0.5, 1.5"`` (the traces);
- the names of a relabel step: one line per value of the level,
  ``"RDMS: rlp=ipsilp, llp=contralp"``;
- the levels of a ``Group`` or ``Shrink``: empty for the default (the
  recording site), ``"()"`` for no level, ``"subject, label"`` for one
  grouping, ``"subject, label; cohort"`` for nested groups (Shrink);
- the penalty of a ``Shrink``: ``"cv"``, or numbers in events, one per
  edge of the tree, each a number or a list per event type:
  ``"30, inf"``, ``"[30, 60], inf"``.

The event types of the templates are a table to check
(``EventTypeList``): the types after the steps of the events recipe,
with the start and end of the window of each when the templates have
a window per event type. The forms of the runs signal ``changed`` when
any of their fields changes.
"""

from __future__ import annotations

import ast
import math
import re

from PySide6 import QtCore, QtWidgets

from behapy.dataset import RecordingId
from behapy.templates import Group, Shrink
from behapy.workbench import (
    CombineTypes,
    EventEnds,
    FindEvents,
    KeepEvents,
    LeaveOutEvents,
    Relabel,
    SelectTypes,
)
from behapy.workbench.recipes import BASES

from .theme import error_style

__all__ = [
    "CombineTypesForm",
    "ErtForm",
    "EventEndsForm",
    "EventTypeList",
    "FindEventsForm",
    "KeepEventsForm",
    "LeaveOutEventsForm",
    "RelabelForm",
    "STEP_FORMS",
    "SelectTypesForm",
    "StepDialog",
    "TemplateForm",
    "describe_step",
    "levels_text",
    "names_text",
    "parse_levels",
    "parse_names",
    "parse_penalty",
    "parse_relabel",
    "parse_window",
    "penalty_text",
    "relabel_text",
    "window_text",
]

_POOLINGS = {
    "recording": "One template per recording",
    "all": "One template for all recordings",
    "group": "One template per group (Group)",
    "shrink": "Per recording, shrunk towards its group and all (Shrink)",
}


# ----------------------------------------------------------------------
# Values as text


def _number(value) -> str:
    value = float(value)
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(value)


def _float(text: str, what: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{what}: {text!r} is not a number.") from None


def names_text(names) -> str:
    if names is None:
        return ""
    if isinstance(names, str):
        return names
    return ", ".join(names)


def parse_names(text: str) -> tuple:
    """Names separated by commas; empty gives ``()``."""
    return tuple(p.strip() for p in text.split(",") if p.strip())


def _pair_text(pair) -> str:
    return f"{_number(pair[0])}, {_number(pair[1])}"


def _parse_pair(text: str, what: str) -> tuple:
    parts = [p for p in re.split(r"[,\s]+", text.strip().strip("()[]")) if p]
    if len(parts) != 2:
        raise ValueError(f"{what}: give the start and the end in seconds, as '-1, 2'.")
    return (_float(parts[0], what), _float(parts[1], what))


def window_text(window) -> str:
    """One window, or one per event type."""
    if window is None:
        return ""
    if isinstance(window, dict):
        return "; ".join(f"{k}: {_pair_text(v)}" for k, v in window.items())
    return _pair_text(window)


def parse_window(text: str, what: str = "The window"):
    """``(start, end)``, or a dict of them by event type; None for an
    empty text."""
    text = text.strip()
    if not text:
        return None
    if ":" not in text:
        return _parse_pair(text, what)
    window = {}
    for part in text.split(";"):
        if not part.strip():
            continue
        name, sep, pair = part.partition(":")
        if not sep or not name.strip():
            raise ValueError(f"{what}: write 'type: start, end' for each event type.")
        window[name.strip()] = _parse_pair(pair, f"{what} of {name.strip()!r}")
    return window


def relabel_text(names: dict) -> str:
    return "\n".join(
        f"{value}: " + ", ".join(f"{a}={b}" for a, b in renames.items())
        for value, renames in names.items()
    )


def parse_relabel(text: str) -> dict:
    """One line per value of the level: ``value: old=new, old=new``."""
    names = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        value, sep, renames = line.partition(":")
        if not sep or not value.strip():
            raise ValueError(f"Write each line as 'value: old=new, old=new', not {line!r}.")
        pairs = {}
        for item in renames.split(","):
            if not item.strip():
                continue
            old, sep, new = item.partition("=")
            if not sep or not old.strip() or not new.strip():
                raise ValueError(f"Write each renaming as 'old=new', not {item.strip()!r}.")
            pairs[old.strip()] = new.strip()
        names[value.strip()] = pairs
    return names


def levels_text(levels) -> str:
    if levels is None:
        return ""
    if isinstance(levels, str):
        return levels
    if isinstance(levels, list):
        return "; ".join(names_text(group) for group in levels)
    return names_text(levels) if levels else "()"


def parse_levels(text: str):
    """None for an empty text, ``()`` for ``"()"``, a tuple of names, or
    a list of tuples for groups separated by ``;``."""
    text = text.strip()
    if not text:
        return None
    if text == "()":
        return ()
    if ";" in text:
        return [parse_names(part) for part in text.split(";") if part.strip()]
    return parse_names(text)


def penalty_text(penalty) -> str:
    if isinstance(penalty, str):
        return penalty
    if isinstance(penalty, (list, tuple)):
        return ", ".join(
            "[" + ", ".join(_number(v) for v in p) + "]" if isinstance(p, (list, tuple))
            else _number(p)
            for p in penalty
        )
    return _number(penalty)


def parse_penalty(text: str):
    """``"cv"``, a number, or a list of numbers or lists of numbers."""
    text = text.strip()
    if text == "cv":
        return "cv"
    try:
        value = ast.literal_eval(re.sub(r"\binf\b", "1e999", text))
    except (ValueError, SyntaxError):
        raise ValueError(
            f"The penalty is 'cv' or numbers in events, such as '30, inf', not {text!r}."
        ) from None

    def check(v, depth):
        if isinstance(v, bool) or not isinstance(v, (int, float, list, tuple)):
            raise ValueError(f"The penalty holds {v!r}, which is not a number.")
        if isinstance(v, (list, tuple)):
            if depth > 1:
                raise ValueError("The penalty is numbers, or lists of numbers per event type.")
            return [check(x, depth + 1) for x in v]
        return float(v)

    return check(value, 0)


# ----------------------------------------------------------------------
# The steps of an events recipe


def describe_find(step: FindEvents) -> str:
    """What a find step finds, as a sentence: "For each pel, the first
    mag after it, within 5 s → REWmag; the other mag → NOREWmag"."""
    source, reference = names_text(step.source), names_text(step.reference)
    if step.direction == "forward":
        text = f"For each {source}, the first {reference} after it"
    else:
        text = f"For each {source}, the last {reference} before it"
    if step.tolerance is not None:
        text += f", within {step.tolerance:g} s"
    if step.reject:
        text += f", unless {names_text(step.reject)} comes between"
    if not step.allow_exact_matches:
        text += ", not at the same time"
    if step.bins is not None:
        text += f"; named by the delay: {names_text(step.labels)}"
    elif step.concatenate_as is not None:
        text += f" → {step.concatenate_as}"
    if step.add_inverse_as is not None:
        text += f"; the other {reference} → {step.add_inverse_as}"
    return text


def describe_step(step) -> str:
    """One line that says what a step does."""
    if isinstance(step, Relabel):
        parts = [
            f"{value}: " + ", ".join(f"{a}→{b}" for a, b in renames.items())
            for value, renames in step.names.items()
        ]
        return f"Rename by {step.level}: " + "; ".join(parts)
    if isinstance(step, FindEvents):
        return describe_find(step)
    if isinstance(step, CombineTypes):
        text = f"Combine {names_text(step.types)} → {step.name}"
        return text if step.keep else text + " (replacing them)"
    if isinstance(step, SelectTypes):
        return "Keep " + names_text(step.types)
    if isinstance(step, KeepEvents):
        text = f"{names_text(step.types)} where {step.where}"
        if step.name is not None:
            text += f" → {step.name}"
        if step.others is not None:
            text += f"; the others → {step.others}"
        elif step.keep:
            text += f" (keeping {names_text(step.types)})"
        else:
            text += "; the others are left out"
        return text
    if isinstance(step, EventEnds):
        text = f"The end of each {names_text(step.types)} → {step.name}"
        return text if step.keep else text + " (replacing them)"
    if isinstance(step, LeaveOutEvents):
        reasons = sorted({pick[3] for pick in step.picks if pick[3]})
        n = step.n_events
        text = f"Leave out {n} event{'s' if n != 1 else ''} by hand"
        return text + (f" ({', '.join(reasons)})" if reasons else "")
    raise TypeError(f"Not a step: {step!r}.")


def _form_layout(widget) -> QtWidgets.QFormLayout:
    layout = QtWidgets.QFormLayout(widget)
    layout.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    return layout


def _line(tooltip: str, text: str = "") -> QtWidgets.QLineEdit:
    field = QtWidgets.QLineEdit(text)
    field.setToolTip(tooltip)
    return field


def _watch(form: QtWidgets.QWidget) -> None:
    """Emit ``form.changed`` when any field of the form changes."""

    def changed(*_):
        form.changed.emit()

    for field in form.findChildren(QtWidgets.QLineEdit):
        field.textChanged.connect(changed)
    for field in form.findChildren(QtWidgets.QPlainTextEdit):
        field.textChanged.connect(changed)
    for field in form.findChildren(QtWidgets.QComboBox):
        field.currentIndexChanged.connect(changed)
    for field in form.findChildren(QtWidgets.QAbstractButton):
        if field.isCheckable():
            field.toggled.connect(changed)
    for field in form.findChildren(QtWidgets.QAbstractSpinBox):
        field.valueChanged.connect(changed)
    for field in form.findChildren(EventTypeList):
        field.changed.connect(changed)


_NAME = QtCore.Qt.ItemDataRole.UserRole
# the columns of the start and the end of the window of a type
_START, _END = 1, 2


class _SecondsBox(QtWidgets.QDoubleSpinBox):
    """A time in seconds; the wheel turns it only once it has the focus,
    so that the wheel scrolls the form past it."""

    def __init__(self, value: float):
        super().__init__()
        self.setRange(-1e5, 1e5)
        self.setDecimals(3)
        self.setSingleStep(0.1)
        self.setValue(value)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class EventTypeList(QtWidgets.QWidget):
    """The event types of a fit, each checked or not, and the window of
    each.

    The table holds the event types after the steps of the events recipe
    (``set_types``), each one checked unless it was unchecked, so that a
    type that a step adds comes checked. ``names()`` gives the checked
    types in the order of the table, as ``event_types`` takes them: None
    when they are all the types in the order of their names, which is
    what None fits. The table is in the order of the names, but after
    ``set_names`` of names in another order: that order matters to the
    penalties per event type of a ``Shrink``. A name given to
    ``set_names`` that the events do not have stays in the table while it
    is checked, marked "no events".

    With ``set_per_type(True)`` the table shows the start and the end of
    the window of each type. A type has the window of ``set_window``
    until its own is changed in the table or given by ``set_windows``;
    ``windows()`` gives those of the checked types.

    Signals:
        changed: A type was checked or unchecked, the types changed, or
            a window.
        checks_changed: Types were checked or unchecked, in the table or
            by ``set_names``.
    """

    changed = QtCore.Signal()
    checks_changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        # the names in the order of the table, those unchecked, the types
        # after the steps, and the names of set_names
        self._order: list = []
        self._unchecked: set = set()
        self._types: list = []
        self._named: set = set()
        # the window of every type, and those of the types given their own
        self._window: tuple = (-1.0, 2.0)
        self._windows: dict = {}
        self._per_type = False
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Event type", "Start (s)", "End (s)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for column in (_START, _END):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.setToolTip(
            "The event types after the steps of the Events pane: those checked are fitted. "
            "A type that a step adds comes checked."
        )
        self.table.itemChanged.connect(self._item_changed)
        self.all_button = QtWidgets.QPushButton("All")
        self.all_button.setToolTip("Check every event type")
        self.all_button.clicked.connect(lambda: self._check_all(True))
        self.none_button = QtWidgets.QPushButton("None")
        self.none_button.setToolTip("Uncheck every event type")
        self.none_button.clicked.connect(lambda: self._check_all(False))
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.all_button)
        buttons.addWidget(self.none_button)
        buttons.addStretch(1)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        self._show_windows()

    def _shown(self) -> list:
        """The names of the table: the types, and the names of set_names
        that are checked."""
        types = set(self._types)
        return [
            n for n in self._order
            if n in types or (n in self._named and n not in self._unchecked)
        ]

    def _show_windows(self) -> None:
        for column in (_START, _END):
            self.table.setColumnHidden(column, not self._per_type)
        self.table.horizontalHeader().setVisible(self._per_type)
        self._fit_height()

    def _fit_height(self) -> None:
        """As tall as the rows, from two to eight, and the header."""
        rows = min(max(self.table.rowCount(), 2), 8)
        header = self.table.horizontalHeader().sizeHint().height() if self._per_type else 0
        row = self.table.verticalHeader().defaultSectionSize()
        self.table.setFixedHeight(header + rows * row + 2 * self.table.frameWidth())

    def _fill(self) -> None:
        self._order = self._shown()
        types = set(self._types)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self._order))
        for row, name in enumerate(self._order):
            item = QtWidgets.QTableWidgetItem(name if name in types else f"{name} (no events)")
            item.setData(_NAME, name)
            item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                QtCore.Qt.CheckState.Unchecked if name in self._unchecked
                else QtCore.Qt.CheckState.Checked
            )
            if name not in types:
                item.setToolTip("No events of this type after the steps")
            self.table.setItem(row, 0, item)
            for column, value in zip((_START, _END), self.window_of(name)):
                box = _SecondsBox(value)
                box.setToolTip(
                    f"The {'start' if column == _START else 'end'} of the window of {name!r} "
                    "in seconds from the event"
                )
                box.setEnabled(name not in self._unchecked)
                box.valueChanged.connect(lambda _, name=name: self._box_changed(name))
                self.table.setCellWidget(row, column, box)
        self.table.blockSignals(False)
        self._fit_height()
        self.changed.emit()

    def _boxes(self, name: str) -> tuple:
        row = self._order.index(name)
        return self.table.cellWidget(row, _START), self.table.cellWidget(row, _END)

    def _box_changed(self, name: str) -> None:
        start, end = self._boxes(name)
        self._windows[name] = (start.value(), end.value())
        self.changed.emit()

    def set_types(self, types) -> None:
        """The event types after the steps. A type not in the table comes
        checked, unless it was unchecked before; one that is gone leaves
        the table."""
        types = list(types)
        if types == self._types:
            return
        self._types = types
        in_order = self._order == sorted(self._order)
        self._order += [n for n in types if n not in self._order]
        if in_order:
            self._order.sort()
        self._fill()

    def set_names(self, names) -> None:
        """Check these types, in this order, and uncheck the others; None
        checks every type."""
        if names is None:
            self._order = sorted(self._types)
            self._unchecked = set()
            self._named = set()
        else:
            names = list(dict.fromkeys(names))
            rest = sorted(set(self._types) - set(names))
            self._order = sorted(names + rest) if names == sorted(names) else names + rest
            self._unchecked = set(rest)
            self._named = set(names)
        self._fill()
        self.checks_changed.emit()

    def checked(self) -> list:
        """The checked types, in the order of the table."""
        return [n for n in self._shown() if n not in self._unchecked]

    def names(self) -> tuple | None:
        """The checked types in the order of the table; None when they
        are all the types in the order of their names."""
        checked = self.checked()
        if checked == sorted(self._types):
            return None
        return tuple(checked)

    def set_per_type(self, per_type: bool) -> None:
        """Show the window of each type, or not."""
        self._per_type = bool(per_type)
        self._show_windows()
        self.changed.emit()

    def window_of(self, name: str) -> tuple:
        """The window of a type: its own, or that of every type."""
        return self._windows.get(name, self._window)

    def set_window(self, window: tuple) -> None:
        """The window of every type that has not been given its own."""
        self._window = (float(window[0]), float(window[1]))
        for name in self._order:
            if name in self._windows:
                continue
            for box, value in zip(self._boxes(name), self._window):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        self.changed.emit()

    def set_windows(self, windows: dict) -> None:
        """The windows of the types given their own; the others have that
        of every type."""
        self._windows = {name: (float(w[0]), float(w[1])) for name, w in windows.items()}
        self._fill()

    def windows(self) -> dict:
        """The window of each checked type, in the order of the table."""
        return {name: self.window_of(name) for name in self.checked()}

    def _item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        name = item.data(_NAME)
        checked = item.checkState() == QtCore.Qt.CheckState.Checked
        if checked:
            self._unchecked.discard(name)
        else:
            self._unchecked.add(name)
        for box in self._boxes(name):
            box.setEnabled(checked)
        self.checks_changed.emit()
        self.changed.emit()

    def _check_all(self, checked: bool) -> None:
        shown = set(self._shown())
        if checked:
            self._unchecked -= shown
        else:
            self._unchecked |= shown
        self._fill()
        self.checks_changed.emit()


class RelabelForm(QtWidgets.QWidget):
    """A ``Relabel`` step: rename event types by the value of a level."""

    kind = "Relabel"
    title = "Rename event types by a recording level"
    changed = QtCore.Signal()

    def __init__(self, step: Relabel | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.level = QtWidgets.QComboBox()
        self.level.addItems(RecordingId.LEVELS)
        self.level.setCurrentText("label")
        self.names = QtWidgets.QPlainTextEdit()
        self.names.setPlaceholderText("RDMS: rlp=ipsilp, llp=contralp\nLDMS: rlp=contralp, llp=ipsilp")
        self.names.setToolTip(
            "One line per value of the level: the event types renamed for the "
            "recordings of that value"
        )
        layout.addRow("Level", self.level)
        layout.addRow("Renamings", self.names)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.level.setCurrentText(step.level)
            self.names.setPlainText(relabel_text(step.names))
        _watch(self)

    def value(self) -> Relabel:
        return Relabel(self.level.currentText(), parse_relabel(self.names.toPlainText()))


def _types_completer(field: QtWidgets.QLineEdit, types) -> None:
    """Complete the last of the names typed in ``field`` from ``types``."""
    types = sorted(types)
    if not types:
        return
    completer = QtWidgets.QCompleter(types, field)
    completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
    completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)

    def typed(text: str) -> None:
        last = re.split(r"[,\s]+", text)[-1]
        completer.setCompletionPrefix(last)
        if last and field.hasFocus():
            completer.complete()

    def chosen(name: str) -> None:
        parts = re.split(r"([,\s]+)", field.text())
        parts[-1] = name
        field.setText("".join(parts))

    completer.setWidget(field)
    field.textEdited.connect(typed)
    completer.activated.connect(chosen)


def _checked_line(check: QtWidgets.QCheckBox, field: QtWidgets.QLineEdit) -> None:
    """A field that its check box turns on: typing in it checks it, and
    the field is greyed while it is unchecked."""
    field.setEnabled(check.isChecked())
    check.toggled.connect(field.setEnabled)

    def typed(text: str) -> None:
        if text.strip() and not check.isChecked():
            check.setChecked(True)

    field.textChanged.connect(typed)


class FindEventsForm(QtWidgets.QWidget):
    """A ``FindEvents`` step, as a sentence: "For each pel, find the
    first mag after it, within 5 s, unless lp comes between them; name
    the events found REWmag, and the other mag NOREWmag"."""

    kind = "FindEvents"
    title = "Find events around others"
    changed = QtCore.Signal()

    def __init__(self, step: FindEvents | None = None, types=(), parent=None):
        super().__init__(parent)
        grid = QtWidgets.QGridLayout(self)
        grid.setColumnStretch(1, 1)
        self.source = _line("The event types each of whose events looks for one of the others: 'pel'")
        self.reference = _line("The event types whose events are found: 'mag'")
        self.reject = _line("Event types whose events, between the two, make it no match: 'lp'")
        for field in (self.source, self.reference, self.reject):
            _types_completer(field, types)
        self.direction = QtWidgets.QComboBox()
        self.direction.addItem("first", "forward")
        self.direction.addItem("last", "backward")
        self.direction.setToolTip(
            "first … after it: each source event finds the next reference event; "
            "last … before it: the reference event just before it"
        )
        self.side = QtWidgets.QLabel("after it")
        self.within = QtWidgets.QCheckBox("within")
        self.tolerance = _line("The longest time between the two events, in seconds", "")
        self.tolerance.setMaximumWidth(90)
        self.unless = QtWidgets.QCheckBox("unless")
        self.concatenate_as = _line("The new event type of the events found: 'REWmag'")
        self.inverse = QtWidgets.QCheckBox("Name the other")
        self.add_inverse_as = _line("The new event type of the events of the reference types not found")
        self.split = QtWidgets.QCheckBox("Split the found by delay")
        self.bins = _line("A number of bins of the delay, or their edges in seconds: '0, 1, 2, 5'")
        self.labels = _line("The new event type of each bin: 'fast, mid, slow'")
        self.exact = QtWidgets.QCheckBox("An event at the same moment counts")
        self.exact.setChecked(True)
        _checked_line(self.within, self.tolerance)
        _checked_line(self.unless, self.reject)
        _checked_line(self.inverse, self.add_inverse_as)
        _checked_line(self.split, self.bins)
        _checked_line(self.split, self.labels)
        row = 0
        grid.addWidget(QtWidgets.QLabel("For each"), row, 0)
        grid.addWidget(self.source, row, 1, 1, 3)
        row += 1
        grid.addWidget(QtWidgets.QLabel("find the"), row, 0)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(self.direction)
        line.addWidget(self.reference, 1)
        line.addWidget(self.side)
        grid.addLayout(line, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.within, row, 0)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(self.tolerance)
        line.addWidget(QtWidgets.QLabel("s"))
        line.addStretch(1)
        grid.addLayout(line, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.unless, row, 0)
        line = QtWidgets.QHBoxLayout()
        line.addWidget(self.reject, 1)
        line.addWidget(QtWidgets.QLabel("comes between them"))
        grid.addLayout(line, row, 1, 1, 3)
        row += 1
        grid.addWidget(QtWidgets.QLabel("Name the events found"), row, 0)
        grid.addWidget(self.concatenate_as, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.inverse, row, 0)
        grid.addWidget(self.add_inverse_as, row, 1, 1, 3)
        row += 1
        grid.addWidget(self.split, row, 0)
        grid.addWidget(self.bins, row, 1)
        grid.addWidget(self.labels, row, 2, 1, 2)
        row += 1
        grid.addWidget(self.exact, row, 0, 1, 4)
        row += 1
        self.types_label = QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}")
        self.types_label.setWordWrap(True)
        grid.addWidget(self.types_label, row, 0, 1, 4)
        self.direction.currentIndexChanged.connect(self._direction_changed)
        self.reference.textChanged.connect(self._reference_changed)
        if step is not None:
            self.reference.setText(names_text(step.reference))
            self.source.setText(names_text(step.source))
            self.reject.setText(names_text(step.reject))
            self.direction.setCurrentIndex(self.direction.findData(step.direction))
            self.exact.setChecked(step.allow_exact_matches)
            self.tolerance.setText("" if step.tolerance is None else _number(step.tolerance))
            self.concatenate_as.setText(step.concatenate_as or "")
            self.add_inverse_as.setText(step.add_inverse_as or "")
            if isinstance(step.bins, tuple):
                self.bins.setText(", ".join(_number(b) for b in step.bins))
            elif step.bins is not None:
                self.bins.setText(str(step.bins))
            self.labels.setText(names_text(step.labels))
        self._reference_changed()
        _watch(self)

    def _direction_changed(self, *_) -> None:
        self.side.setText("after it" if self.direction.currentData() == "forward" else "before it")

    def _reference_changed(self, *_) -> None:
        names = parse_names(self.reference.text()) if self.reference.text().strip() else ()
        self.inverse.setText(f"Name the other {names_text(names)}" if len(names) == 1 else "Name the others")

    def value(self) -> FindEvents:
        bins = None
        bins_text = self.bins.text().strip() if self.split.isChecked() else ""
        if bins_text:
            if re.fullmatch(r"\d+", bins_text):
                bins = int(bins_text)
            else:
                bins = tuple(_float(b, "The bins") for b in re.split(r"[,\s]+", bins_text) if b)
        tolerance = self.tolerance.text().strip() if self.within.isChecked() else ""
        labels = self.labels.text().strip() if self.split.isChecked() else ""
        inverse = self.add_inverse_as.text().strip() if self.inverse.isChecked() else ""
        return FindEvents(
            parse_names(self.reference.text()),
            parse_names(self.source.text()),
            reject=parse_names(self.reject.text()) if self.unless.isChecked() else (),
            direction=self.direction.currentData(),
            allow_exact_matches=self.exact.isChecked(),
            tolerance=_float(tolerance, "The time 'within'") if tolerance else None,
            concatenate_as=self.concatenate_as.text().strip() or None,
            add_inverse_as=inverse or None,
            bins=bins,
            labels=parse_names(labels) if labels else None,
        )


# what "Add a condition" puts into the condition of a keep step, with the
# name of the menu entry
CONDITIONS = (
    ("Time in the session", "60 <= onset < 600"),
    ("Number among its type", "number <= 4"),
    ("Delay to the next event of another type", 'after("mag") <= 2'),
    ("Delay since the last event of another type", 'before("mag") > 5'),
    ("Inside an event of another type", 'during("CS")'),
    ("A recording name", 'session in ("1", "2")'),
)


class KeepEventsForm(QtWidgets.QWidget):
    """A ``KeepEvents`` step: the events of some types that meet a
    condition, named, and the others named or left out."""

    kind = "KeepEvents"
    title = "Keep events where…"
    changed = QtCore.Signal()

    def __init__(self, step: KeepEvents | None = None, types=(), parent=None, *, columns=()):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types whose events are tested: 'CS'")
        _types_completer(self.types, types)
        self.where = _line(
            "What an event must meet to be kept, such as '1 <= trial <= 4', 'onset < 600', "
            "'after(\"mag\") <= 2' or 'during(\"CS\")'"
        )
        self.add_condition = QtWidgets.QToolButton()
        self.add_condition.setText("Add a condition")
        self.add_condition.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(self.add_condition)
        for text, condition in CONDITIONS:
            menu.addAction(text, lambda condition=condition: self.insert(condition))
        self.columns_menu = menu.addMenu("A column of the events file")
        self.add_condition.setMenu(menu)
        self.name = _line("The new type of the events kept; empty: they keep their type")
        self.others_named = QtWidgets.QRadioButton("are named")
        self.others_out = QtWidgets.QRadioButton("are left out")
        self.others_named.setChecked(True)
        self.others = _line("The new type of the events not kept: 'CS_late'")
        self.others_named.toggled.connect(self.others.setEnabled)
        self.keep = QtWidgets.QCheckBox("Keep their events as they are too, beside the new types")
        self.keep.setToolTip("The events are copied into the new types rather than renamed")
        self.leak = QtWidgets.QLabel(
            "Events left out are still in the data: their response goes into the templates "
            "of the events around them. Naming them keeps them in the fit."
        )
        self.leak.setWordWrap(True)
        self.leak.setStyleSheet(error_style(warning=True))
        self.names_label = QtWidgets.QLabel("")
        self.names_label.setWordWrap(True)
        layout.addRow("Of the events of", self.types)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.where, 1)
        row.addWidget(self.add_condition)
        layout.addRow("keep those where", row)
        layout.addRow("Name the events kept", self.name)
        others = QtWidgets.QHBoxLayout()
        others.addWidget(self.others_named)
        others.addWidget(self.others, 1)
        others.addWidget(self.others_out)
        layout.addRow("The others", others)
        layout.addRow("", self.keep)
        layout.addRow(self.leak)
        layout.addRow(self.names_label)
        self.set_context(types, columns)
        if step is not None:
            self.types.setText(names_text(step.types))
            self.where.setText(step.where)
            self.name.setText(step.name or "")
            if step.others is None and not step.keep:
                self.others_out.setChecked(True)
            self.others.setText(step.others or "")
            self.keep.setChecked(step.keep)
        self.others_out.toggled.connect(self._show_leak)
        self.keep.toggled.connect(self._show_leak)
        self._show_leak()
        _watch(self)

    def set_context(self, types, columns=()) -> None:
        """The types and the columns of the events that the step is given."""
        self.columns_menu.clear()
        for column in columns:
            self.columns_menu.addAction(column, lambda column=column: self.insert(f"{column} == 1"))
        self.columns_menu.setEnabled(bool(columns))
        names = ["onset", "duration", "number", "count", *columns]
        self.names_label.setText(
            f"It can read {', '.join(names)}, the names of the recording (subject, session …), "
            f"and after(\"type\"), before(\"type\") and during(\"type\"). "
            f"Types here: {names_text(sorted(types)) or 'none'}"
        )

    def insert(self, condition: str) -> None:
        """Add a condition to those typed, with "and"."""
        text = self.where.text().strip()
        self.where.setText(f"{text} and {condition}" if text else condition)
        self.where.setFocus()

    def _show_leak(self, *_) -> None:
        self.leak.setVisible(self.others_out.isChecked() and not self.keep.isChecked())

    def value(self) -> KeepEvents:
        others = self.others.text().strip() if self.others_named.isChecked() else ""
        return KeepEvents(
            parse_names(self.types.text()),
            self.where.text().strip(),
            name=self.name.text().strip() or None,
            others=others or None,
            keep=self.keep.isChecked(),
        )


class EventEndsForm(QtWidgets.QWidget):
    """An ``EventEnds`` step: an event at the end of each long one."""

    kind = "EventEnds"
    title = "The ends of long events"
    changed = QtCore.Signal()

    def __init__(self, step: EventEnds | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types whose events last: 'CS'")
        _types_completer(self.types, types)
        self.name = _line("The new event type at the end of each: 'CS_off'")
        self.keep = QtWidgets.QCheckBox("Keep the long events too")
        self.keep.setChecked(True)
        layout.addRow("At the end of each", self.types)
        layout.addRow("an event named", self.name)
        layout.addRow("", self.keep)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.types.setText(names_text(step.types))
            self.name.setText(step.name)
            self.keep.setChecked(step.keep)
        _watch(self)

    def value(self) -> EventEnds:
        return EventEnds(parse_names(self.types.text()), self.name.text().strip(), keep=self.keep.isChecked())


def recording_text(key) -> str:
    """A recording by the names that tell recordings apart: "s3 · 4"."""
    return " · ".join(str(v) for v in key)


class LeaveOutEventsForm(QtWidgets.QWidget):
    """A ``LeaveOutEvents`` step: the events picked by hand, a row per
    pick; picks are made in the raster of the Events tab."""

    kind = "LeaveOutEvents"
    title = "Leave out by hand"
    changed = QtCore.Signal()

    def __init__(self, step: LeaveOutEvents | None = None, types=(), parent=None, *, short=None):
        super().__init__(parent)
        # the names of a recording as shown: those that vary
        self.short = short or recording_text
        self.picks: list = list(step.picks) if step is not None else []
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Recording", "Type", "From", "To", "Events", "Reason"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._reason_typed)
        self.remove_button = QtWidgets.QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        help_label = QtWidgets.QLabel(
            "Events picked in the view: choose 'picks events' to drag over them, or Alt+click one. "
            "The recipe keeps each pick by recording, type and onset, so the script leaves out the "
            "same events; if an events file changes and a pick no longer matches an event, the step "
            "says so rather than leaving out a neighbour."
        )
        help_label.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(help_label)
        layout.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.remove_button)
        row.addStretch(1)
        layout.addLayout(row)
        self._fill()

    def _fill(self) -> None:
        from .raster import time_text

        self.table.blockSignals(True)
        self.table.setRowCount(len(self.picks))
        for i, (rec, name, onsets, reason) in enumerate(self.picks):
            values = [self.short(rec), name, time_text(min(onsets), True),
                      time_text(max(onsets), True) if len(onsets) > 1 else "", str(len(onsets)), reason]
            for j, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                flags = QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable
                if j == 5:
                    flags |= QtCore.Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.blockSignals(False)

    def _reason_typed(self, item) -> None:
        if item.column() == 5:
            rec, name, onsets, _ = self.picks[item.row()]
            self.picks[item.row()] = (rec, name, onsets, item.text().strip())
            self.changed.emit()

    def add(self, picks) -> None:
        """Add picks, ``(recording, type, onsets, reason)``."""
        self.picks.extend(picks)
        self._fill()
        self.changed.emit()

    def remove_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            del self.picks[row]
        if rows:
            self._fill()
            self.changed.emit()

    def value(self) -> LeaveOutEvents:
        return LeaveOutEvents(self.picks)


class CombineTypesForm(QtWidgets.QWidget):
    """A ``CombineTypes`` step: a new event type made of the events of
    several."""

    kind = "CombineTypes"
    title = "Combine event types into a new one"
    changed = QtCore.Signal()

    def __init__(self, step: CombineTypes | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types whose events make the new type: 'pel, suc'")
        self.name = _line("The name of the new event type: 'rew'")
        self.keep = QtWidgets.QCheckBox("Keep the events of these types too")
        self.keep.setChecked(True)
        self.keep.setToolTip(
            "Off: the events of these types become events of the new type, as a rename"
        )
        layout.addRow("Types", self.types)
        layout.addRow("New type", self.name)
        layout.addRow("", self.keep)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.types.setText(names_text(step.types))
            self.name.setText(step.name)
            self.keep.setChecked(step.keep)
        _watch(self)

    def value(self) -> CombineTypes:
        return CombineTypes(parse_names(self.types.text()), self.name.text().strip(), self.keep.isChecked())


class SelectTypesForm(QtWidgets.QWidget):
    """A ``SelectTypes`` step: keep the events of some types only."""

    kind = "SelectTypes"
    title = "Keep some event types only"
    changed = QtCore.Signal()

    def __init__(self, step: SelectTypes | None = None, types=(), parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.types = _line("The event types that are kept")
        layout.addRow("Types kept", self.types)
        layout.addRow(QtWidgets.QLabel(f"Types here: {names_text(sorted(types)) or 'none'}"))
        if step is not None:
            self.types.setText(names_text(step.types))
        elif types:
            self.types.setText(names_text(sorted(types)))
        _watch(self)

    def value(self) -> SelectTypes:
        return SelectTypes(parse_names(self.types.text()))


STEP_FORMS = {
    form.kind: form for form in (
        RelabelForm, FindEventsForm, CombineTypesForm, SelectTypesForm, KeepEventsForm,
        EventEndsForm, LeaveOutEventsForm,
    )
}


class StepDialog(QtWidgets.QDialog):
    """A dialog that makes or edits one step; ``step`` holds it once the
    dialog is accepted. A step that its class refuses is not accepted,
    and the dialog shows why.

    Args:
        kind: ``"Relabel"``, ``"FindEvents"``, ``"CombineTypes"`` or
            ``"SelectTypes"``.
        step: The step to edit, or None for a new one.
        types: The event types that the step is given, to name them.
    """

    def __init__(self, kind: str, step=None, types=(), parent=None):
        super().__init__(parent)
        self.form = STEP_FORMS[kind](step, types)
        self.setWindowTitle(self.form.title)
        self.step = None
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet(error_style())
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.form)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.resize(520, self.sizeHint().height())

    def accept(self) -> None:
        try:
            self.step = self.form.value()
        except (ValueError, TypeError) as e:
            self.error.setText(str(e))
            return
        super().accept()


# ----------------------------------------------------------------------
# The analyses


class ErtForm(QtWidgets.QWidget):
    """The arguments of ``extract_erts`` but the data and the events:
    ``values()`` gives them as ``ErtRecipe`` takes them.

    Signals:
        changed: A field changed.
    """

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.window = _line(
            "The window of each trace in seconds from the event, '-1, 2', or one per "
            "event type, 'REWmag: -1, 2; pel: -0.5, 1.5'",
            "-1.0, 2.0",
        )
        self.method = QtWidgets.QComboBox()
        self.method.addItem("None", None)
        self.method.addItem("Subtract the baseline", "baseline")
        self.method.addItem("z-score to the baseline", "z")
        self.method.setToolTip("What each trace is made relative to")
        self.baseline_window = _line(
            "The baseline window in seconds from the event, as the window; needed "
            "with a method",
        )
        layout.addRow("Window (s)", self.window)
        layout.addRow("Relative to", self.method)
        layout.addRow("Baseline window (s)", self.baseline_window)
        _watch(self)

    def values(self) -> dict:
        window = parse_window(self.window.text())
        if window is None:
            raise ValueError("The window is needed.")
        return {
            "window": window,
            "method": self.method.currentData(),
            "baseline_window": parse_window(self.baseline_window.text(), "The baseline window"),
        }

    def set_recipe(self, recipe) -> None:
        self.window.setText(window_text(recipe.window))
        self.method.setCurrentIndex(
            0 if recipe.method is None else self.method.findData(recipe.method)
        )
        self.baseline_window.setText(window_text(recipe.baseline_window))


class TemplateForm(QtWidgets.QWidget):
    """The arguments of ``two_level_fit`` but the data and the events:
    ``values()`` gives them as ``TemplateRecipe`` takes them. The event
    types are those after the steps, which ``set_types`` gives.

    The window is one for every type, or, with "A window per event type"
    checked, that of each type in the table of the types (a dict of the
    checked types). A type has the window typed above until its own is
    changed in the table. With a window per type, ``event_types`` is None
    when every type is checked, in the order of the names; otherwise it
    names the checked types, so that the fit has no warning of the types
    without a window. A recipe with a window per type and
    ``event_types`` None, whose windows say which types are fitted, is
    given back as it is until a type is checked or unchecked.

    Signals:
        changed: A field changed, or the event types.
    """

    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = _form_layout(self)
        self.window = _line(
            "The window of the templates in seconds from the event, '-1, 2'; with a "
            "window per event type, that of each type until it is changed in the table",
            "-1.0, 2.0",
        )
        self.per_type = QtWidgets.QCheckBox("A window per event type")
        self.per_type.setToolTip(
            "Give each event type its own window, in the table of the event types"
        )
        self.pooling = QtWidgets.QComboBox()
        for key, text in _POOLINGS.items():
            self.pooling.addItem(text, key)
        self.levels = _line(
            "The recording levels of a group: empty for the recording site, '()' for "
            "none, 'subject, label'; for Shrink, nested groups as 'subject; cohort'"
        )
        self.penalty = _line(
            "'cv' to choose the penalties by cross-validation, or penalties in events "
            "per edge of the tree, from the recording upwards: '30, inf'",
            "cv",
        )
        self.block_s = QtWidgets.QDoubleSpinBox()
        self.block_s.setRange(0.001, 1e6)
        self.block_s.setDecimals(3)
        self.block_s.setValue(300.0)
        self.block_s.setToolTip("The length of the time blocks of the cross-validation")
        self.folds = QtWidgets.QSpinBox()
        self.folds.setRange(2, 1000)
        self.folds.setValue(6)
        self.intercept = QtWidgets.QCheckBox("A constant per recording")
        self.intercept.setChecked(True)
        self.basis = QtWidgets.QComboBox()
        self.basis.addItem("A free value per offset", None)
        for name in BASES:
            self.basis.addItem(name.replace("_", " ").capitalize(), name)
        self.n_basis = QtWidgets.QSpinBox()
        self.n_basis.setRange(1, 1000)
        self.n_basis.setValue(8)
        self.n_basis.setToolTip("The number of basis functions")
        self.min_events = QtWidgets.QSpinBox()
        self.min_events.setRange(0, 1_000_000)
        self.min_events.setValue(10)
        self.min_events.setToolTip("The fewest events of a type that a template is fitted from")
        self.event_types = EventTypeList()
        self.per_event = QtWidgets.QCheckBox("Fit the scale of every event")
        self.per_event.setChecked(True)
        self.non_negative = QtWidgets.QCheckBox("Hold the scales at zero or above")
        self.non_negative.setChecked(True)
        self.non_negative.setToolTip(
            "A response that goes the other way, or none, gets the scale 0; off: "
            "the unconstrained scales, negative ones included"
        )
        basis = QtWidgets.QHBoxLayout()
        basis.addWidget(self.basis, 1)
        basis.addWidget(QtWidgets.QLabel("functions"))
        basis.addWidget(self.n_basis)
        window = QtWidgets.QHBoxLayout()
        window.addWidget(self.window, 1)
        window.addWidget(self.per_type)
        layout.addRow("Window (s)", window)
        layout.addRow("Event types", self.event_types)
        layout.addRow("Pooling", self.pooling)
        layout.addRow("Group levels", self.levels)
        layout.addRow("Penalty", self.penalty)
        layout.addRow("Block (s)", self.block_s)
        layout.addRow("Folds", self.folds)
        layout.addRow("", self.intercept)
        layout.addRow("Basis", basis)
        layout.addRow("Fewest events", self.min_events)
        layout.addRow("", self.per_event)
        layout.addRow("", self.non_negative)
        self.pooling.currentIndexChanged.connect(self._enable)
        self.per_event.toggled.connect(self._enable)
        self.basis.currentIndexChanged.connect(self._enable)
        self.window.textChanged.connect(self._window_typed)
        self.per_type.toggled.connect(self.event_types.set_per_type)
        # whether the types fitted are those of the windows of the recipe
        # given (a window per type, event_types None), until a type is
        # checked or unchecked
        self._types_of_windows = False
        self.event_types.checks_changed.connect(self._checks_changed)
        self._enable()
        _watch(self)

    def _checks_changed(self) -> None:
        self._types_of_windows = False

    def _window_typed(self, text: str) -> None:
        """The window of every type that has not been given its own."""
        try:
            window = parse_window(text)
        except ValueError:
            return
        if isinstance(window, tuple):
            self.event_types.set_window(window)

    def set_types(self, types) -> None:
        """The event types after the steps of the events recipe."""
        self.event_types.set_types(types)

    def _enable(self, *_) -> None:
        pooling = self.pooling.currentData()
        self.levels.setEnabled(pooling in ("group", "shrink"))
        for field in (self.penalty, self.block_s, self.folds):
            field.setEnabled(pooling == "shrink")
        self.n_basis.setEnabled(self.basis.currentData() is not None)
        self.non_negative.setEnabled(self.per_event.isChecked())

    def pooling_value(self):
        pooling = self.pooling.currentData()
        if pooling == "group":
            return Group(parse_levels(self.levels.text()))
        if pooling == "shrink":
            return Shrink(
                parse_levels(self.levels.text()),
                parse_penalty(self.penalty.text()),
                self.block_s.value(),
                self.folds.value(),
            )
        return pooling

    def values(self) -> dict:
        window = parse_window(self.window.text())
        if window is None:
            raise ValueError("The templates need a window: '-1, 2'.")
        if isinstance(window, dict):
            raise ValueError(
                "Type one window here, '-1, 2', and check 'A window per event type' to "
                "give each type its own in the table."
            )
        basis = self.basis.currentData()
        if self.per_type.isChecked():
            window = self.event_types.windows()
            checked = list(window)
            every = self._types_of_windows or self.event_types.names() is None
            types = None if every and checked == sorted(checked) else tuple(checked)
        else:
            checked = self.event_types.checked()
            types = self.event_types.names()
        if not checked:
            raise ValueError("Check at least one event type to fit.")
        for name, (start, end) in (window.items() if isinstance(window, dict) else [(None, window)]):
            if end <= start:
                what = "The window" if name is None else f"The window of {name!r}"
                raise ValueError(f"{what} must end after it starts.")
        return {
            "window": window,
            "pooling": self.pooling_value(),
            "intercept": self.intercept.isChecked(),
            "basis": None if basis is None else (basis, self.n_basis.value()),
            "min_events": self.min_events.value(),
            "event_types": types,
            "per_event": self.per_event.isChecked(),
            "non_negative": self.non_negative.isChecked(),
        }

    def set_recipe(self, recipe) -> None:
        per_type = isinstance(recipe.window, dict)
        if per_type:
            # the window above is that of the first type
            first = next(iter(recipe.window.values()), None)
            self.window.setText(window_text(first))
            self.event_types.set_windows(recipe.window)
            names = sorted(recipe.window) if recipe.event_types is None else recipe.event_types
        else:
            self.window.setText(window_text(recipe.window))
            self.event_types.set_windows({})
            names = recipe.event_types
        self.per_type.setChecked(per_type)
        pooling = recipe.pooling
        if isinstance(pooling, Group):
            key = "group"
        elif isinstance(pooling, Shrink):
            key = "shrink"
            self.penalty.setText(penalty_text(pooling.penalty))
            self.block_s.setValue(pooling.block_s)
            self.folds.setValue(pooling.folds)
        else:
            key = pooling
        if isinstance(pooling, (Group, Shrink)):
            self.levels.setText(levels_text(pooling.levels))
        self.pooling.setCurrentIndex(self.pooling.findData(key))
        self.intercept.setChecked(recipe.intercept)
        if recipe.basis is None:
            self.basis.setCurrentIndex(0)
        else:
            self.basis.setCurrentIndex(self.basis.findData(recipe.basis[0]))
            self.n_basis.setValue(recipe.basis[1])
        self.min_events.setValue(recipe.min_events)
        self.event_types.set_names(names)
        self._types_of_windows = per_type and recipe.event_types is None
        self.per_event.setChecked(recipe.per_event)
        self.non_negative.setChecked(recipe.non_negative)
        self._enable()

